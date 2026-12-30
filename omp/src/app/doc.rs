//! One open model (a tab): the project with its undo history, canvas, model checks, 3D preview,
//! run state and results. `OmpApp` holds several of these and shows the active one.

use super::canvas::{Canvas, Selection};
use super::geom_editor::GeomEditorState;
use super::realtime_view::RealtimeView;
use super::results::{self, ResultsView};
use super::ribbon::{
    CaseSubView, GeomSubView, IntegrateSubView, InverseSubView, LifeSubView, ModelSubView, OptSubView, RomSubView,
    StudySubView, Workflow, Workspace,
};
use super::view3d::{self, View3D};
use super::viewkit;
use super::{BottomTab, View};
use eframe::egui;
use omp::mcp::bridge::UiJob;
use omp::model::Project;
use omp::opt::inverse::{InverseMsg, InverseResult};
use omp::opt::schema::{Candidate, DesignLogEntry, EvalStatus, MonteCarloResult, OptSetup, OptimizationResult};
use omp::opt::surrogate::SurrogateModel;
use omp::opt::{McMsg, OptMsg};
use omp::realtime::RtAssessment;
use omp::run::{self, CaseResult, Preview, RunMsg};
use omp::validate::Issue;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlobSlot {
    GeomImport { geom_idx: usize, feat_idx: usize },
    GeomScript { geom_idx: usize },
    AssemblySolidCraft { asm_idx: usize },
    CadDocumentJson { doc_idx: usize },
}

/// Content-addressed weak intern pool for large embedded geometry / CAD text payloads.
///
/// Up to 300 undo/redo snapshots share unchanged `ImportSource::embedded_b64`,
/// `ExternalScriptSource::cached_bytes_b64`, and `AssemblyAsset::solidcraft_json` strings via
/// `Arc<str>` with zero copies; entries are automatically reclaimed once evicted from history.
#[derive(Default)]
struct BlobPool {
    buckets: HashMap<(usize, u64), Vec<Weak<str>>>,
}

impl BlobPool {
    fn hash_str(s: &str) -> u64 {
        super::viewkit::hash_value(s)
    }

    fn intern(&mut self, s: String) -> Arc<str> {
        let key = (s.len(), Self::hash_str(&s));
        let bucket = self.buckets.entry(key).or_default();
        let mut hit: Option<Arc<str>> = None;
        bucket.retain(|w| {
            if let Some(a) = w.upgrade() {
                if hit.is_none() && a.as_ref() == s.as_str() {
                    hit = Some(a);
                }
                true
            } else {
                false
            }
        });
        if let Some(existing) = hit {
            return existing;
        }
        let arc: Arc<str> = Arc::from(s);
        bucket.push(Arc::downgrade(&arc));
        // Periodically prune empty buckets so the map never grows without bound.
        if self.buckets.len() > 256 {
            self.buckets.retain(|_, v| {
                v.retain(|w| w.strong_count() > 0);
                !v.is_empty()
            });
        }
        arc
    }
}

/// One undo/redo snapshot whose large embedded geometry / CAD strings are deduplicated via
/// shared `Arc<str>` references instead of cloned into every history entry.
#[derive(Clone, Debug)]
pub struct UndoSnapshot {
    project: Project,
    blobs: Vec<(BlobSlot, Arc<str>)>,
}

impl std::ops::Deref for UndoSnapshot {
    type Target = Project;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.project
    }
}

impl UndoSnapshot {
    fn pack(mut project: Project, pool: &mut BlobPool) -> Self {
        let mut blobs = Vec::new();
        for (geom_idx, g) in project.geometries.iter_mut().enumerate() {
            for (feat_idx, f) in g.features.iter_mut().enumerate() {
                let src_opt = match &mut f.shape {
                    omp::geom::GeomOp::PointsCsv { src }
                    | omp::geom::GeomOp::ShellMeshImport { src }
                    | omp::geom::GeomOp::SurfaceImport { src }
                    | omp::geom::GeomOp::VolumeImport { src } => Some(src),
                    _ => None,
                };
                if let Some(src) = src_opt
                    && let Some(s) = src.embedded_b64.as_mut()
                    && !s.is_empty()
                {
                    let taken = std::mem::take(s);
                    blobs.push((BlobSlot::GeomImport { geom_idx, feat_idx }, pool.intern(taken)));
                }
            }
            if let Some(ext) = g.external_script.as_mut()
                && let Some(s) = ext.cached_bytes_b64.as_mut()
                && !s.is_empty()
            {
                let taken = std::mem::take(s);
                blobs.push((BlobSlot::GeomScript { geom_idx }, pool.intern(taken)));
            }
        }
        for (asm_idx, a) in project.assemblies.iter_mut().enumerate() {
            if let Some(s) = a.solidcraft_json.as_mut()
                && !s.is_empty()
            {
                let taken = std::mem::take(s);
                blobs.push((BlobSlot::AssemblySolidCraft { asm_idx }, pool.intern(taken)));
            }
        }
        for (doc_idx, cd) in project.cad_documents.iter_mut().enumerate() {
            if !cd.design_json.is_empty() {
                let taken = std::mem::take(&mut cd.design_json);
                blobs.push((BlobSlot::CadDocumentJson { doc_idx }, pool.intern(taken)));
            }
        }
        Self { project, blobs }
    }

    fn unpack(mut self) -> Project {
        for (slot, arc) in self.blobs {
            match slot {
                BlobSlot::GeomImport { geom_idx, feat_idx } => {
                    if let Some(g) = self.project.geometries.get_mut(geom_idx)
                        && let Some(f) = g.features.get_mut(feat_idx)
                    {
                        let src_opt = match &mut f.shape {
                            omp::geom::GeomOp::PointsCsv { src }
                            | omp::geom::GeomOp::ShellMeshImport { src }
                            | omp::geom::GeomOp::SurfaceImport { src }
                            | omp::geom::GeomOp::VolumeImport { src } => Some(src),
                            _ => None,
                        };
                        if let Some(src) = src_opt {
                            src.embedded_b64 = Some(arc.as_ref().to_owned());
                        }
                    }
                }
                BlobSlot::GeomScript { geom_idx } => {
                    if let Some(g) = self.project.geometries.get_mut(geom_idx)
                        && let Some(ext) = g.external_script.as_mut()
                    {
                        ext.cached_bytes_b64 = Some(arc.as_ref().to_owned());
                    }
                }
                BlobSlot::AssemblySolidCraft { asm_idx } => {
                    if let Some(a) = self.project.assemblies.get_mut(asm_idx) {
                        a.solidcraft_json = Some(arc.as_ref().to_owned());
                    }
                }
                BlobSlot::CadDocumentJson { doc_idx } => {
                    if let Some(cd) = self.project.cad_documents.get_mut(doc_idx) {
                        cd.design_json = arc.as_ref().to_owned();
                    }
                }
            }
        }
        self.project
    }
}

/// Active study execution target bound to the main Run button and `F5`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunMode {
    #[default]
    Study,
    Live,
    Optimization,
    Doe,
    MonteCarlo,
    #[allow(dead_code)]
    Inverse,
}

/// Execution category for per-case fingerprinting, result preservation, and overwrite warnings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunKind {
    Regular,
    Optimization,
    Doe,
    MonteCarlo,
    #[allow(dead_code)]
    Inverse,
}

impl RunKind {
    pub fn label(self) -> &'static str {
        match self {
            RunKind::Regular => "study",
            RunKind::Optimization => "optimization",
            RunKind::Doe => "DOE",
            RunKind::MonteCarlo => "Monte Carlo",
            RunKind::Inverse => "inverse",
        }
    }
}

/// Message streamed from the background inverse solver worker thread.
pub enum InverseThreadMsg {
    Progress(InverseMsg),
    Done(Result<InverseResult, String>),
}

/// Partition of active cases into those that already have unmodified results vs those needing execution.
#[derive(Clone, Debug, Default)]
pub struct RunPlan {
    pub active_cases: Vec<usize>,
    pub up_to_date: Vec<(usize, String)>,
    pub pending: Vec<(usize, String)>,
}

struct HashWriter(std::collections::hash_map::DefaultHasher);

impl std::io::Write for HashWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        use std::hash::Hasher;
        self.0.write(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Deterministic fingerprint of all inputs that affect running `case_idx` under `kind`.
/// Ignores `project.name`, `project.description`, `project.notes`, subassembly navigation state,
/// and other cases' active flags or parameter values. Avoids serializing heavy geometry meshes.
pub fn case_run_fingerprint(project: &Project, case_idx: usize, kind: RunKind) -> u64 {
    use std::hash::Hasher;
    let rooted = omp::subassembly::rooted(project);
    let p = omp::opt::project_for_case(&rooted, case_idx);
    let mut w = HashWriter(std::collections::hash_map::DefaultHasher::new());
    let kind_tag: u8 = match kind {
        RunKind::Regular => 0,
        RunKind::Optimization => 1,
        RunKind::Doe => 2,
        RunKind::MonteCarlo => 3,
        RunKind::Inverse => 4,
    };
    w.0.write_u8(kind_tag);
    let _ = serde_json::to_writer(&mut w, &p.study);
    let _ = serde_json::to_writer(&mut w, &p.cases.params);
    let _ = serde_json::to_writer(&mut w, &p.cases.choice_params);
    let _ = serde_json::to_writer(&mut w, &p.components);
    let _ = serde_json::to_writer(&mut w, &p.connections);
    let _ = serde_json::to_writer(&mut w, &p.subs);
    let _ = serde_json::to_writer(&mut w, &p.physics_flags);
    let _ = serde_json::to_writer(&mut w, &p.materials);
    let _ = serde_json::to_writer(&mut w, &p.tables);
    let _ = serde_json::to_writer(&mut w, &p.scripts);
    w.0.write_usize(p.geometries.len());
    for g in &p.geometries {
        w.0.write_u32(g.id);
        w.0.write_usize(g.name.len());
        w.0.write(g.name.as_bytes());
        w.0.write_usize(g.features.len());
        w.0.write_u32(g.next_feature_id);
        let _ = serde_json::to_writer(&mut w, &g.mesh_spec);
    }
    w.0.write_usize(p.assemblies.len());
    match kind {
        RunKind::Regular => {}
        RunKind::Optimization | RunKind::Doe => {
            let _ = serde_json::to_writer(&mut w, &p.opt);
            if p.opt.as_ref().is_some_and(|o| o.settings.rdo_sigma_weight > 0.0) {
                let _ = serde_json::to_writer(&mut w, &p.mc);
            }
        }
        RunKind::MonteCarlo => {
            let _ = serde_json::to_writer(&mut w, &p.mc);
        }
        RunKind::Inverse => {
            let _ = serde_json::to_writer(&mut w, &p.inverse);
        }
    }
    w.0.finish()
}

fn case_display_name(project: &Project, ci: usize) -> String {
    project
        .cases
        .cases
        .get(ci)
        .map(|c| c.name.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("Case {}", ci + 1))
}

/// In-flight background `.ompr` save job.
pub struct SaveJob {
    pub path: PathBuf,
    saved_project: Project,
    /// `results_rev` of the results the job is writing
    results_rev: u64,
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
    /// Cached `can_undo()` flag refreshed alongside `dirty_flag` so toolbars read a bool in O(1).
    pub can_undo_flag: bool,
    /// Monotonically incremented whenever `saved` changes.
    saved_rev: u64,
    /// Last `(geom_rev, saved_rev)` at which `dirty_flag` was computed cleanly.
    dirty_cache: Option<(u64, u64)>,
    /// `geom_rev` at which `project == base` was last verified (O(1) fast path for idle repaints).
    base_clean_rev: Option<u64>,
    /// Content-addressed weak pool deduplicating embedded geometry/CAD payloads across undo/redo.
    blob_pool: BlobPool,
    /// undo / redo history of committed model states (with `Arc<str>`-deduplicated embedded payloads)
    pub undo: Vec<UndoSnapshot>,
    pub redo: Vec<UndoSnapshot>,
    /// last committed state; edits in progress (drags, typing) are committed when they end
    pub base: Project,
    pub edit_at: Instant,
    pub view: View,
    pub workflow: Workflow,
    pub workspace: Workspace,
    pub geom_sub: GeomSubView,
    pub model_sub: ModelSubView,
    /// Horizontal split ratio (`0.18..=0.82`) between Map and 3D preview in `ModelSubView::Split`.
    pub model_split: f32,
    pub study_sub: StudySubView,
    pub case_sub: CaseSubView,
    pub opt_sub: OptSubView,
    pub life_sub: LifeSubView,
    pub rom_sub: RomSubView,
    pub inverse_sub: InverseSubView,
    pub int_sub: IntegrateSubView,
    /// Selected execution mode for the primary Run button and `F5`.
    pub run_mode: RunMode,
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
    /// Per-case optimization / DOE results (kept sorted by `.case`).
    pub opt_results: Vec<Arc<OptimizationResult>>,
    /// Per-case Monte Carlo results (kept sorted by `.case`).
    pub mc_results: Vec<Arc<MonteCarloResult>>,
    /// Fingerprints of finished, unmodified regular-run results by case index.
    pub case_fingerprints: BTreeMap<usize, u64>,
    /// Fingerprints of finished, unmodified optimization / DOE results by case index.
    pub opt_case_fingerprints: BTreeMap<usize, u64>,
    /// Fingerprints of finished, unmodified Monte Carlo results by case index.
    pub mc_case_fingerprints: BTreeMap<usize, u64>,
    /// Snapshots captured when a regular run started; committed as each case finishes cleanly.
    run_case_fps: BTreeMap<usize, u64>,
    /// Snapshots captured when an opt/DOE run started; committed as each case finishes cleanly.
    opt_run_fps: BTreeMap<usize, u64>,
    /// Snapshots captured when a Monte Carlo run started; committed as each case finishes cleanly.
    mc_run_fps: BTreeMap<usize, u64>,
    /// Monotonically bumped whenever results or fingerprints change (used to cache Run Setup badges).
    results_rev: u64,
    /// Cached `(geom_rev, results_rev, completed_case_indices)` for Run Setup status display.
    completed_cache: (u64, u64, BTreeSet<usize>),
    /// `results_rev` at the last load or successful save
    saved_results_rev: u64,
    /// a failed save or open that the app has not shown yet
    pub alert: Option<String>,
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
    pub inverse_rx: Option<Receiver<InverseThreadMsg>>,
    pub inverse_cancel: Arc<AtomicBool>,
    pub inverse_result: Option<Arc<InverseResult>>,
    pub inverse_progress: Option<(usize, usize, Option<f64>, String)>,
    pub inverse_error: Option<String>,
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
    /// Default run mode for the ROM / PINN workflow: use DOE when design variables are configured,
    /// Monte Carlo when an uncertain-variable PINN/UQ setup is configured, otherwise run the base
    /// simulation study (e.g. models with embedded pre-trained `rom_*` blocks or case sweeps).
    fn default_rom_run_mode(project: &Project) -> RunMode {
        if project.opt.as_ref().is_some_and(|o| !o.vars.is_empty()) {
            RunMode::Doe
        } else if project.mc.as_ref().is_some_and(|m| !m.vars.is_empty()) {
            RunMode::MonteCarlo
        } else {
            RunMode::Study
        }
    }

    pub fn new(project: Project, path: Option<PathBuf>) -> Doc {
        let init_wf = Workflow::from_model(project.infer_workflow());
        let init_run_mode = match init_wf {
            Workflow::Realtime => RunMode::Live,
            Workflow::Optimization => {
                if project.opt.as_ref().is_some_and(|o| !o.vars.is_empty()) {
                    RunMode::Optimization
                } else if project.mc.as_ref().is_some_and(|m| !m.vars.is_empty()) {
                    RunMode::MonteCarlo
                } else if super::availability::has_topology(&project) {
                    RunMode::Study
                } else {
                    RunMode::Doe
                }
            }
            Workflow::Rom => Self::default_rom_run_mode(&project),
            Workflow::Inverse => RunMode::Inverse,
            Workflow::Analysis | Workflow::Lifecycle | Workflow::Integration => RunMode::Study,
        };
        Doc {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            issues: omp::subassembly::validate(&project),
            saved: project.clone(),
            base: project.clone(),
            dirty_flag: false,
            can_undo_flag: false,
            saved_rev: 1,
            dirty_cache: Some((1, 1)),
            base_clean_rev: Some(1),
            blob_pool: BlobPool::default(),
            undo: vec![],
            redo: vec![],
            edit_at: Instant::now(),
            results_name: project.name.clone(),
            model_gen: 1,
            results_gen: None,
            project,
            path,
            view: View::Map,
            workflow: init_wf,
            workspace: Workspace::Model,
            geom_sub: GeomSubView::Cad,
            model_sub: ModelSubView::Map,
            model_split: 0.5,
            study_sub: StudySubView::Run,
            case_sub: CaseSubView::Cases,
            opt_sub: OptSubView::Problem,
            life_sub: LifeSubView::Fatigue,
            rom_sub: RomSubView::Explorer,
            inverse_sub: InverseSubView::Setup,
            int_sub: IntegrateSubView::Calibrate,
            run_mode: init_run_mode,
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
            opt_results: vec![],
            mc_results: vec![],
            case_fingerprints: BTreeMap::new(),
            opt_case_fingerprints: BTreeMap::new(),
            mc_case_fingerprints: BTreeMap::new(),
            run_case_fps: BTreeMap::new(),
            opt_run_fps: BTreeMap::new(),
            mc_run_fps: BTreeMap::new(),
            results_rev: 1,
            saved_results_rev: 1,
            alert: None,
            completed_cache: (0, 0, BTreeSet::new()),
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
            inverse_rx: None,
            inverse_cancel: Arc::new(AtomicBool::new(false)),
            inverse_result: None,
            inverse_progress: None,
            inverse_error: None,
            save_job: None,
            just_saved: None,
            messages: vec![],
            desc_edit: None,
            changed_at: Some(Instant::now() - Duration::from_secs(10)),
            preview: None,
            preview_rev: 0,
            preview_rx: None,
            preview_view: View3D { field: view3d::Field::None, show_glyphs: true, ..Default::default() },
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
        if is_default_project_name(&p.name)
            && let Some(stem) = path.as_deref().and_then(file_model_name)
        {
            p.name = stem;
        }
        let mut d = Doc::new(p, path);
        for m in notes {
            let msg = if newer_format || m.starts_with("warning:") { m } else { format!("upgraded: {m}") };
            d.messages.push((false, msg));
        }
        d.messages.push((false, format!("loaded '{}'", d.title())));
        d
    }

    /// Name shown on the tab and in the window title.
    pub fn title(&self) -> String {
        let n = self.project.name.trim();
        if !is_default_project_name(n) {
            return n.to_string();
        }
        if let Some(stem) = self.path.as_deref().and_then(file_model_name) {
            return stem;
        }
        "Untitled".into()
    }

    pub fn running(&self) -> bool {
        self.rx.is_some() || self.opt_rx.is_some() || self.mc_rx.is_some() || self.inverse_rx.is_some()
    }

    /// Requests cooperative cancellation of any active simulation, optimization, Monte Carlo, inverse, or live run.
    pub fn stop_run(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.opt_cancel.store(true, Ordering::Relaxed);
        self.mc_cancel.store(true, Ordering::Relaxed);
        self.inverse_cancel.store(true, Ordering::Relaxed);
        if self.rt_running() {
            self.rt.stop(false);
        }
    }

    /// Returns the effective Run button mode allowed by the active workflow (falling back when
    /// `Live` is unsupported for the current study/physics).
    pub fn effective_run_mode(&self) -> RunMode {
        let allowed = self.workflow.allowed_run_modes();
        let mode_ok = |m: RunMode| allowed.contains(&m) && (m != RunMode::Live || self.live_supported());
        if mode_ok(self.run_mode) {
            return self.run_mode;
        }
        allowed.iter().copied().find(|&m| mode_ok(m)).unwrap_or(RunMode::Study)
    }

    /// Switches the active engineering workflow and lands on a relevant visible workspace tab.
    /// The workflow is view state: it is written to the project only when the model is saved.
    pub fn set_workflow(&mut self, wf: Workflow) {
        self.workflow = wf;
        let target = if wf == Workflow::Analysis {
            if wf.includes(self.workspace) {
                self.workspace
            } else {
                Workspace::Model
            }
        } else {
            wf.default_workspace()
        };
        if wf == Workflow::Lifecycle {
            let has_fatigue = self.results.iter().any(|r| {
                r.error.is_none()
                    && r.kind == omp::model::StudyKind::Transient
                    && r.time.len() > 1
                    && !r.channels.is_empty()
            });
            if !has_fatigue && self.life_sub == LifeSubView::Fatigue {
                self.life_sub = LifeSubView::ComponentLife;
            }
        } else if wf == Workflow::Rom {
            if !super::rom_explorer::has_exportable_rom(self.id) && self.rom_sub == RomSubView::Explorer {
                self.rom_sub = RomSubView::Pino;
            }
        }
        self.set_workspace(target);
        match wf {
            Workflow::Realtime => {
                self.run_mode = if self.live_supported() { RunMode::Live } else { RunMode::Study };
            }
            Workflow::Optimization => {
                self.run_mode = if self.project.opt.as_ref().is_some_and(|o| !o.vars.is_empty()) {
                    RunMode::Optimization
                } else if self.project.mc.as_ref().is_some_and(|m| !m.vars.is_empty()) {
                    RunMode::MonteCarlo
                } else if super::availability::has_topology(&self.project) {
                    RunMode::Study
                } else {
                    RunMode::Doe
                };
            }
            Workflow::Rom => {
                self.run_mode = Self::default_rom_run_mode(&self.project);
            }
            Workflow::Inverse => {
                self.run_mode = RunMode::Inverse;
            }
            Workflow::Analysis | Workflow::Lifecycle | Workflow::Integration => {
                self.run_mode = RunMode::Study;
            }
        }
    }

    /// Switches the active workflow workspace and keeps legacy `self.view` and active `workflow` synchronized.
    pub fn set_workspace(&mut self, ws: Workspace) {
        if !self.workflow.includes(ws) {
            self.workflow = Workflow::for_workspace(ws);
        }
        self.workspace = ws;
        self.view = match ws {
            Workspace::Geometry | Workspace::Model => View::Map,
            Workspace::Study => View::RunSetup,
            Workspace::CaseSetup => View::Cases,
            Workspace::Optimize
            | Workspace::Lifecycle
            | Workspace::Rom
            | Workspace::Inverse
            | Workspace::Integrate
            | Workspace::Results => View::Results,
            Workspace::Live => View::Realtime,
        };
        match ws {
            Workspace::Live if self.live_supported() => self.run_mode = RunMode::Live,
            Workspace::Optimize => {
                self.run_mode = match self.opt_sub {
                    OptSubView::McSetup | OptSubView::Uncertainty => RunMode::MonteCarlo,
                    OptSubView::Topology => RunMode::Study,
                    _ if self.project.opt.as_ref().is_some_and(|o| !o.vars.is_empty()) => RunMode::Optimization,
                    _ => self.run_mode,
                };
            }
            Workspace::Lifecycle => {
                self.run_mode = match self.life_sub {
                    LifeSubView::UqSetup => RunMode::MonteCarlo,
                    _ => RunMode::Study,
                };
            }
            Workspace::Rom => {
                self.run_mode = Self::default_rom_run_mode(&self.project);
            }
            Workspace::Inverse => {
                self.run_mode = RunMode::Inverse;
            }
            Workspace::Study | Workspace::CaseSetup | Workspace::Integrate => {
                self.run_mode = RunMode::Study;
            }
            _ => {}
        }
    }

    /// Switches workspace when internal solver callbacks update legacy `self.view`.
    pub fn sync_workspace_from_view(&mut self) {
        match self.view {
            View::Map => {
                if !matches!(self.workspace, Workspace::Geometry | Workspace::Model) {
                    self.workspace = Workspace::Model;
                }
            }
            View::Cases => {
                self.workspace = Workspace::CaseSetup;
                if !self.workflow.includes(Workspace::CaseSetup) {
                    self.workflow = Workflow::Analysis;
                }
            }
            View::RunSetup => {
                self.workspace = Workspace::Study;
                if !self.workflow.includes(Workspace::Study) {
                    self.workflow = Workflow::Analysis;
                }
            }
            View::Results => {
                if !matches!(
                    self.workspace,
                    Workspace::Results
                        | Workspace::Optimize
                        | Workspace::Lifecycle
                        | Workspace::Rom
                        | Workspace::Inverse
                        | Workspace::Integrate
                ) {
                    self.workspace = Workspace::Results;
                }
            }
            View::Realtime => {
                self.workspace = Workspace::Live;
                if !self.workflow.includes(Workspace::Live) {
                    self.workflow = Workflow::Realtime;
                }
            }
        }
    }

    /// True when the active workspace/sub-view is a full-bleed canvas (map or 3D viewport) over
    /// which the project tree and inspector float with a 10 px margin; false for document/chart pages.
    pub fn is_canvas_view(&self) -> bool {
        match self.workspace {
            Workspace::Geometry | Workspace::Model | Workspace::Live => true,
            Workspace::Study
            | Workspace::CaseSetup
            | Workspace::Lifecycle
            | Workspace::Rom
            | Workspace::Inverse
            | Workspace::Integrate => false,
            Workspace::Optimize => matches!(self.opt_sub, OptSubView::Topology),
            Workspace::Results => matches!(
                self.rview.tab,
                super::results::RTab::Animation | super::results::RTab::Cfd | super::results::RTab::Nozzle
            ),
        }
    }

    /// Mean progress fraction `[0, 1]` of the active simulation, optimization, Monte Carlo, or inverse job.
    pub fn run_progress_fraction(&self) -> Option<f32> {
        if !self.progress.is_empty() {
            let sum: f32 = self.progress.iter().map(|(_, f)| *f).sum();
            return Some((sum / self.progress.len() as f32).clamp(0.0, 1.0));
        }
        if let Some((done, total, _)) = &self.opt_progress
            && *total > 0
        {
            return Some((*done as f32 / *total as f32).clamp(0.0, 1.0));
        }
        if let Some((done, total, _)) = &self.mc_progress
            && *total > 0
        {
            return Some((*done as f32 / *total as f32).clamp(0.0, 1.0));
        }
        if let Some((done, total, _, _)) = &self.inverse_progress
            && *total > 0
        {
            return Some((*done as f32 / *total as f32).clamp(0.0, 1.0));
        }
        None
    }

    pub fn saving(&self) -> bool {
        self.save_job.is_some()
    }

    pub fn rt_running(&self) -> bool {
        self.rt.is_running()
    }

    /// True when the model contains or references any geometry, CAD document, or assembly.
    pub fn has_geometry(&self) -> bool {
        !self.project.geometries.is_empty()
            || !self.project.cad_documents.is_empty()
            || !self.project.assemblies.is_empty()
            || self.project.components.iter().any(|c| c.geom.is_some())
    }

    /// True when interactive Live mode is supported for the selected study and physics.
    pub fn live_supported(&self) -> bool {
        if self.project.study.kind != omp::model::StudyKind::Transient {
            return false;
        }
        let scope = omp::scope::RunScope::of(&self.project);
        if scope.empty {
            return true;
        }
        !omp::chem::has_chem(&self.project)
            && (scope.mech || scope.circuit || scope.magnetic || scope.thermal || scope.gas)
    }

    /// First active case index of the project (falls back to 0).
    pub fn active_case(&self) -> usize {
        self.project.cases.cases.iter().position(|c| c.active).unwrap_or(0)
    }

    /// All active case indices of the project (falls back to `[0]` when `cases.cases` is empty).
    pub fn active_cases(&self) -> Vec<usize> {
        if self.project.cases.cases.is_empty() {
            vec![0]
        } else {
            self.project.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| i).collect()
        }
    }

    /// Partitions active cases into those that already have unmodified results for `kind` vs
    /// those that are new or whose inputs changed.
    pub fn plan_run(&self, kind: RunKind) -> RunPlan {
        let active_cases = self.active_cases();
        let mut up_to_date = Vec::new();
        let mut pending = Vec::new();
        for &ci in &active_cases {
            let cname = case_display_name(&self.project, ci);
            let fp = case_run_fingerprint(&self.project, ci, kind);
            let has_current = match kind {
                RunKind::Regular => {
                    self.results_belong_to_doc()
                        && self.results.iter().any(|r| r.case == ci && r.error.is_none())
                        && self.case_fingerprints.get(&ci) == Some(&fp)
                }
                RunKind::Optimization | RunKind::Doe => {
                    self.opt_results.iter().any(|r| r.case == ci) && self.opt_case_fingerprints.get(&ci) == Some(&fp)
                }
                RunKind::MonteCarlo => {
                    self.mc_results.iter().any(|r| r.case == ci) && self.mc_case_fingerprints.get(&ci) == Some(&fp)
                }
                RunKind::Inverse => false,
            };
            if has_current {
                up_to_date.push((ci, cname));
            } else {
                pending.push((ci, cname));
            }
        }
        RunPlan { active_cases, up_to_date, pending }
    }

    /// Set of case indices that currently have an unmodified finished result (Regular, Opt/DOE, or MC).
    /// Cached against `(geom_rev, results_rev)` so calling it every frame in Run Setup is O(1).
    pub fn completed_cases(&mut self) -> BTreeSet<usize> {
        if self.completed_cache.0 == self.geom_rev && self.completed_cache.1 == self.results_rev {
            return self.completed_cache.2.clone();
        }
        let mut set = BTreeSet::new();
        let n = self.project.cases.cases.len();
        for ci in 0..n {
            let has_reg = self.results_belong_to_doc()
                && self.results.iter().any(|r| r.case == ci && r.error.is_none())
                && self.case_fingerprints.get(&ci) == Some(&case_run_fingerprint(&self.project, ci, RunKind::Regular));
            let has_opt = !has_reg
                && self.opt_results.iter().any(|r| r.case == ci)
                && self.opt_case_fingerprints.get(&ci).is_some_and(|&fp| {
                    fp == case_run_fingerprint(&self.project, ci, RunKind::Optimization)
                        || fp == case_run_fingerprint(&self.project, ci, RunKind::Doe)
                });
            let has_mc = !has_reg
                && !has_opt
                && self.mc_results.iter().any(|r| r.case == ci)
                && self.mc_case_fingerprints.get(&ci)
                    == Some(&case_run_fingerprint(&self.project, ci, RunKind::MonteCarlo));
            if has_reg || has_opt || has_mc {
                set.insert(ci);
            }
        }
        self.completed_cache = (self.geom_rev, self.results_rev, set.clone());
        set
    }

    fn merge_opt_result(&mut self, arc: Arc<OptimizationResult>) {
        match self.opt_results.iter().position(|r| r.case == arc.case) {
            Some(i) => self.opt_results[i] = arc,
            None => {
                self.opt_results.push(arc);
                self.opt_results.sort_by_key(|r| r.case);
            }
        }
        self.opt_result = self.opt_results.first().cloned();
        self.results_rev = self.results_rev.wrapping_add(1);
    }

    fn merge_mc_result(&mut self, arc: Arc<MonteCarloResult>) {
        match self.mc_results.iter().position(|r| r.case == arc.case) {
            Some(i) => self.mc_results[i] = arc,
            None => {
                self.mc_results.push(arc);
                self.mc_results.sort_by_key(|r| r.case);
            }
        }
        self.mc_result = self.mc_results.first().cloned();
        self.results_rev = self.results_rev.wrapping_add(1);
    }

    /// Launches a real-time interactive simulation session and switches to the Realtime view.
    pub fn start_realtime(&mut self, ctx: &egui::Context, assessment: RtAssessment) {
        if self.running() || self.rt_running() {
            return;
        }
        self.fresh = false;
        let case = self.active_case();
        self.rt.start(self.project.clone(), case, assessment, ctx);
        self.set_workspace(Workspace::Live);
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
        self.case_fingerprints.clear();
        self.run_case_fps.clear();
        self.results_rev = self.results_rev.wrapping_add(1);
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

    /// Results were computed or changed since the model was last saved or loaded.
    pub fn results_unsaved(&self) -> bool {
        self.results_rev != self.saved_results_rev
            && (self.results_belong_to_doc()
                || !self.opt_results.is_empty()
                || !self.mc_results.is_empty()
                || self.opt_result.is_some()
                || self.mc_result.is_some())
    }

    /// Closing this tab would lose changes or results, or stop a run.
    pub fn has_unsaved_work(&self) -> bool {
        self.dirty() || self.results_unsaved() || self.running() || self.rt_running()
    }

    /// Records a failed save or open for the message log and the error banner.
    fn fail(&mut self, text: String) {
        self.alert = Some(text.clone());
        self.messages.push((true, text));
    }

    /// Nothing was done in this tab: a model nobody edited, no results, no run.
    pub fn pristine(&self) -> bool {
        self.fresh
            && !self.running()
            && !self.rt_running()
            && self.undo.is_empty()
            && self.results.is_empty()
            && self.opt_results.is_empty()
            && self.mc_results.is_empty()
            && self.opt_result.is_none()
            && self.mc_result.is_none()
            && !self.dirty()
    }

    /// Whether `self.results` belong to the active model in this tab (robust to renaming `project.name`).
    pub fn results_belong_to_doc(&self) -> bool {
        !self.results.is_empty() && self.results_gen == Some(self.model_gen)
    }

    /// There are finished results of this model that a save can store.
    pub fn has_saveable_results(&self) -> bool {
        !self.running()
            && (self.results_belong_to_doc()
                || !self.opt_results.is_empty()
                || !self.mc_results.is_empty()
                || self.opt_result.is_some()
                || self.mc_result.is_some())
    }

    /// Stops the run and the sound; call before the tab goes away.
    pub fn dispose(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.opt_cancel.store(true, Ordering::Relaxed);
        self.mc_cancel.store(true, Ordering::Relaxed);
        self.inverse_cancel.store(true, Ordering::Relaxed);
        self.rt.stop(false);
        self.rview.audio.stop();
    }

    /// Stores results loaded from an .ompr file as the results of this model.
    pub fn set_loaded_results(&mut self, results: Vec<CaseResult>) {
        self.messages.push((false, format!("Loaded {}", viewkit::plural(results.len(), "saved result case"))));
        self.case_fingerprints.clear();
        for r in &results {
            if r.error.is_none() {
                self.case_fingerprints.insert(r.case, case_run_fingerprint(&self.project, r.case, RunKind::Regular));
            }
        }
        self.results = Arc::new(results);
        self.results_name = self.project.name.clone();
        self.results_gen = Some(self.model_gen);
        self.results_project = Some(self.project.clone());
        self.results_rev = self.results_rev.wrapping_add(1);
        self.saved_results_rev = self.results_rev;
        self.rview.reset(&self.results);
    }

    /// Stores optimization and Monte Carlo results loaded from an `.ompr` file.
    pub fn set_loaded_opt_mc(&mut self, opt: Option<OptimizationResult>, mc: Option<MonteCarloResult>) {
        if let Some(mut o) = opt {
            let peers = std::mem::take(&mut o.peer_cases);
            let mut all = Vec::with_capacity(1 + peers.len());
            all.push(o);
            all.extend(peers);
            all.sort_by_key(|r| r.case);
            let total_cands: usize = all.iter().map(|r| r.candidates.len()).sum();
            self.messages.push((
                false,
                if all.len() > 1 {
                    format!("loaded optimization archive ({} cases, {total_cands} candidates)", all.len())
                } else {
                    format!("loaded optimization archive ({total_cands} candidates)")
                },
            ));
            self.opt_results.clear();
            self.opt_case_fingerprints.clear();
            for mut r in all {
                r.peer_cases.clear();
                self.design_log.extend(r.log.iter().cloned());
                let kind = if r.method_used.starts_with("DOE") { RunKind::Doe } else { RunKind::Optimization };
                self.opt_case_fingerprints.insert(r.case, case_run_fingerprint(&self.project, r.case, kind));
                self.opt_results.push(Arc::new(r));
            }
            self.opt_result = self.opt_results.first().cloned();
            self.rview.opt_view.sync_opt(self.opt_result.as_deref());
        }
        if let Some(mut m) = mc {
            let peers = std::mem::take(&mut m.peer_cases);
            let mut all = Vec::with_capacity(1 + peers.len());
            all.push(m);
            all.extend(peers);
            all.sort_by_key(|r| r.case);
            let total_samples: usize = all.iter().map(|r| r.samples_x.len()).sum();
            self.messages.push((
                false,
                if all.len() > 1 {
                    format!("loaded Monte Carlo archive ({} cases, {total_samples} samples)", all.len())
                } else {
                    format!("loaded Monte Carlo archive ({total_samples} samples)")
                },
            ));
            self.mc_results.clear();
            self.mc_case_fingerprints.clear();
            for mut r in all {
                r.peer_cases.clear();
                self.mc_case_fingerprints
                    .insert(r.case, case_run_fingerprint(&self.project, r.case, RunKind::MonteCarlo));
                self.mc_results.push(Arc::new(r));
            }
            self.mc_result = self.mc_results.first().cloned();
            self.rview.opt_view.sync_mc(self.mc_result.as_deref());
        }
        self.results_rev = self.results_rev.wrapping_add(1);
        self.saved_results_rev = self.results_rev;
        if !self.opt_results.is_empty() || !self.mc_results.is_empty() {
            self.rview.tab = results::RTab::DesignSpace;
        }
    }

    /// Call after every edit of the project.
    pub fn touch(&mut self) {
        self.geom_rev = self.geom_rev.wrapping_add(1);
        self.dirty_cache = None;
        self.base_clean_rev = None;
        self.changed_at = Some(Instant::now());
        self.edit_at = Instant::now();
        self.issues = omp::subassembly::validate(&self.project);
    }

    /// Refreshes `dirty_flag` and `can_undo_flag` with an O(1) revision fast path on idle repaints
    /// so multi-MB embedded geometry strings are never compared byte-by-byte at 60 Hz.
    pub fn refresh_flags(&mut self, may_have_edited: bool) {
        if may_have_edited || self.dirty_cache != Some((self.geom_rev, self.saved_rev)) {
            self.dirty_flag = self.dirty();
            self.dirty_cache = Some((self.geom_rev, self.saved_rev));
        }
        if !self.undo.is_empty() {
            self.can_undo_flag = true;
        } else if !may_have_edited && self.base_clean_rev == Some(self.geom_rev) {
            self.can_undo_flag = false;
        } else {
            let differed = self.project != self.base;
            self.can_undo_flag = differed;
            self.base_clean_rev = (!differed).then_some(self.geom_rev);
        }
    }

    /// Records finished edits in the undo history. An edit is finished when no mouse button
    /// is held and no text field is being typed in (or typing paused for a second).
    pub fn track_history(&mut self, ctx: &egui::Context) {
        if self.geom_editor.interacting {
            return;
        }
        let (down, may_have_edited) = ctx.input(|i| {
            let d = i.pointer.any_down();
            let edited = d
                || i.pointer.any_pressed()
                || i.pointer.any_released()
                || i.events
                    .iter()
                    .any(|e| !matches!(e, egui::Event::PointerMoved(_) | egui::Event::MouseWheel { .. }));
            (d, edited)
        });
        if !may_have_edited && self.base_clean_rev == Some(self.geom_rev) {
            return;
        }
        if omp::subassembly::same_model(&self.project, &self.base) {
            self.base.nav = self.project.nav.clone();
            self.base_clean_rev = Some(self.geom_rev);
            return;
        }
        let typing = ctx.egui_wants_keyboard_input() && self.edit_at.elapsed() < Duration::from_millis(900);
        if down || typing {
            return;
        }
        self.commit();
    }

    pub fn commit(&mut self) {
        if omp::subassembly::same_model(&self.project, &self.base) {
            self.base.nav = self.project.nav.clone();
            self.base_clean_rev = Some(self.geom_rev);
            return;
        }
        let prev = std::mem::replace(&mut self.base, self.project.clone());
        self.recorder.record_diff(&prev, &self.project);
        let snap = UndoSnapshot::pack(prev, &mut self.blob_pool);
        self.undo.push(snap);
        if self.undo.len() > 300 {
            self.undo.remove(0);
        }
        self.redo.clear();
        if self.shown_cad_editor().is_none() && self.geom_editor.embedded_doc_id.is_some() {
            self.geom_editor.cad_ui.model_edits = self.geom_editor.cad_ui.model_edits.saturating_add(1);
            self.geom_editor.cad_ui.model_undone = 0;
        }
        // edits that bypassed touch() (context menus) still refresh checks and preview
        self.touch();
        self.base_clean_rev = Some(self.geom_rev);
        self.can_undo_flag = !self.undo.is_empty();
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty() || self.project != self.base
    }

    pub fn undo(&mut self) {
        self.commit();
        if let Some(snap) = self.undo.pop() {
            let p = snap.unpack();
            let depth = self.project.nav.len();
            let old = std::mem::replace(&mut self.project, p);
            self.redo.push(UndoSnapshot::pack(old, &mut self.blob_pool));
            self.after_history(depth);
        }
    }

    pub fn redo(&mut self) {
        self.commit();
        if let Some(snap) = self.redo.pop() {
            let p = snap.unpack();
            let depth = self.project.nav.len();
            let old = std::mem::replace(&mut self.project, p);
            self.undo.push(UndoSnapshot::pack(old, &mut self.blob_pool));
            self.after_history(depth);
        }
    }

    /// The live CAD editor while it is on screen.
    fn shown_cad_editor(&mut self) -> Option<&mut solidcraft_embed_ui::EmbeddedCadEditor> {
        let st = &mut self.geom_editor;
        let shown = self.workspace == super::ribbon::Workspace::Geometry
            && st.stage == super::geom_editor::GeomEditorStage::SketchCad
            && (st.embedded_doc_id.is_some() || st.cad_ui.scratch);
        st.embedded_cad.as_mut().filter(|ed| shown && ed.has_wgpu())
    }

    /// `(undo, redo)`: does the next step belong to the CAD editor on screen? Materials, interfaces and other model
    /// edits made in Design after the last CAD edit come first. A design that was just loaded, for example by an undo
    /// in another workspace, has no steps of its own yet: there the history of the model goes on.
    fn cad_history(&mut self) -> (bool, bool) {
        let (edits, undone) = (self.geom_editor.cad_ui.model_edits, self.geom_editor.cad_ui.model_undone);
        let Some(ed) = self.shown_cad_editor() else { return (false, false) };
        ((ed.can_undo() || ed.is_editing()) && edits == 0, ed.can_redo() && undone == 0)
    }

    /// Does the embedded CAD editor handle the undo and redo keys by itself now?
    pub fn cad_owns_undo(&mut self) -> bool {
        let (edits, undone) = (self.geom_editor.cad_ui.model_edits, self.geom_editor.cad_ui.model_undone);
        let shown = self.shown_cad_editor().is_some_and(|ed| ed.can_undo() || ed.can_redo() || ed.is_editing());
        shown && edits == 0 && undone == 0
    }

    /// Whether Undo and Redo do something, for their buttons.
    pub fn history_flags(&mut self) -> (bool, bool) {
        let (cad_undo, cad_redo) = self.cad_history();
        let model = (self.can_undo_flag, !self.redo.is_empty());
        let cad = self.shown_cad_editor().map_or((false, false), |ed| (ed.can_undo(), ed.can_redo()));
        (if cad_undo { cad.0 } else { model.0 }, if cad_redo { cad.1 } else { model.1 })
    }

    /// Undo as the user means it: the last step of the CAD editor while that is being used, else of the model.
    pub fn undo_last(&mut self) {
        if self.cad_history().0 {
            if let Some(ed) = self.shown_cad_editor()
                && (ed.can_undo() || ed.is_editing())
            {
                ed.undo();
                self.geom_editor.cad_ui.cad_undo_redo_sync = true;
            }
            return;
        }
        let had = !self.undo.is_empty() || self.project != self.base;
        self.undo();
        if had {
            let ui = &mut self.geom_editor.cad_ui;
            if ui.model_edits > 0 {
                ui.model_edits -= 1;
                ui.model_undone += 1;
            }
        }
    }

    pub fn redo_last(&mut self) {
        if self.cad_history().1 {
            if let Some(ed) = self.shown_cad_editor()
                && ed.can_redo()
            {
                ed.redo();
                self.geom_editor.cad_ui.cad_undo_redo_sync = true;
            }
            return;
        }
        let had = !self.redo.is_empty();
        self.redo();
        if had {
            let ui = &mut self.geom_editor.cad_ui;
            if ui.model_undone > 0 {
                ui.model_undone -= 1;
                ui.model_edits += 1;
            }
        }
    }

    /// Copies the currently selected component(s) and their internal connections.
    pub fn copy_selected(&self) -> Option<super::canvas::ComponentClipboard> {
        self.canvas.copy_selected(&self.project)
    }

    /// Pastes `clip` into this document and commits an undo snapshot when anything was pasted.
    pub fn paste_clipboard(&mut self, clip: &mut super::canvas::ComponentClipboard, at: Option<[f32; 2]>) -> bool {
        if !self.canvas.paste_clipboard(&mut self.project, clip, at) {
            return false;
        }
        self.commit();
        true
    }

    /// Duplicates the currently selected component(s) (preserving internal connections) and
    /// commits an undo snapshot.
    pub fn duplicate_selected(&mut self) -> bool {
        if !self.canvas.duplicate_selected(&mut self.project) {
            return false;
        }
        self.commit();
        true
    }

    /// Renames component `id` while enforcing non-empty, unique component names, committing an
    /// undo snapshot when the name actually changes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn rename_component(&mut self, id: u32, new_name: &str) -> Result<String, super::props::RenameError> {
        let before = self.project.comp(id).map(|c| c.name.clone());
        let renamed = super::props::rename_component_unique(&mut self.project, id, new_name)?;
        if before.as_deref() != Some(renamed.as_str()) {
            self.commit();
        }
        Ok(renamed)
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
        self.base_clean_rev = Some(self.geom_rev);
        self.can_undo_flag = !self.undo.is_empty();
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
        super::cad_workspace::follow_project(&mut self.geom_editor, &self.project);
        self.geom_editor.cad_ui.clear_status();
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
        let (touched, replaced, results_changed, opt_mc_changed, saved_now) =
            (c.touched, c.replaced, c.results_changed, c.opt_mc_changed, c.saved_now);
        let _ = job.reply.send(r);
        if touched || replaced {
            super::cad_workspace::follow_project(&mut self.geom_editor, &self.project);
        }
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
            self.case_fingerprints.clear();
            self.opt_case_fingerprints.clear();
            self.mc_case_fingerprints.clear();
            self.run_case_fps.clear();
            self.opt_run_fps.clear();
            self.mc_run_fps.clear();
            self.inverse_result = None;
            self.inverse_error = None;
            self.results_rev = self.results_rev.wrapping_add(1);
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
            self.case_fingerprints.clear();
            for r in self.results.iter() {
                if r.error.is_none() {
                    self.case_fingerprints
                        .insert(r.case, case_run_fingerprint(&self.project, r.case, RunKind::Regular));
                }
            }
            self.results_rev = self.results_rev.wrapping_add(1);
            self.rview.reset(&self.results);
            // results of the tool run belong to the model as it is now
            self.results_gen = if self.results.is_empty() { None } else { Some(self.model_gen) };
            self.results_project = if self.results.is_empty() { None } else { Some(self.project.clone()) };
            if self.results_belong_to_doc() && !replaced {
                self.view = View::Results;
            }
        }
        if opt_mc_changed {
            self.opt_results.clear();
            self.opt_case_fingerprints.clear();
            if let Some(mut o) = opt_tmp {
                let peers = std::mem::take(&mut o.peer_cases);
                let mut all = Vec::with_capacity(1 + peers.len());
                all.push(o);
                all.extend(peers);
                all.sort_by_key(|r| r.case);
                for mut r in all {
                    r.peer_cases.clear();
                    let kind = if r.method_used.starts_with("DOE") { RunKind::Doe } else { RunKind::Optimization };
                    self.opt_case_fingerprints.insert(r.case, case_run_fingerprint(&self.project, r.case, kind));
                    self.opt_results.push(Arc::new(r));
                }
            }
            self.opt_result = self.opt_results.first().cloned();
            self.mc_results.clear();
            self.mc_case_fingerprints.clear();
            if let Some(mut m) = mc_tmp {
                let peers = std::mem::take(&mut m.peer_cases);
                let mut all = Vec::with_capacity(1 + peers.len());
                all.push(m);
                all.extend(peers);
                all.sort_by_key(|r| r.case);
                for mut r in all {
                    r.peer_cases.clear();
                    self.mc_case_fingerprints
                        .insert(r.case, case_run_fingerprint(&self.project, r.case, RunKind::MonteCarlo));
                    self.mc_results.push(Arc::new(r));
                }
            }
            self.mc_result = self.mc_results.first().cloned();
            self.results_rev = self.results_rev.wrapping_add(1);
            self.rview.opt_view.sync_opt(self.opt_result.as_deref());
            self.rview.opt_view.sync_mc(self.mc_result.as_deref());
            if !results_changed {
                self.rview.reset(&self.results);
            }
            if !replaced && (!self.opt_results.is_empty() || !self.mc_results.is_empty()) {
                self.view = View::Results;
                self.rview.tab = results::RTab::DesignSpace;
            }
        } else {
            self.opt_result = opt_tmp.map(Arc::new).or_else(|| self.opt_results.first().cloned());
            self.mc_result = mc_tmp.map(Arc::new).or_else(|| self.mc_results.first().cloned());
        }
        if saved_now {
            self.saved = self.project.clone();
            self.saved_rev = self.saved_rev.wrapping_add(1);
            self.dirty_flag = false;
            self.dirty_cache = Some((self.geom_rev, self.saved_rev));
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
        self.inverse_cancel.store(true, Ordering::Relaxed);
        self.rx = None;
        self.opt_rx = None;
        self.mc_rx = None;
        self.inverse_rx = None;
        self.run_project = None;
        self.results_project = None;
        self.run_case_fps.clear();
        self.opt_run_fps.clear();
        self.mc_run_fps.clear();
        self.progress.clear();
        self.opt_progress = None;
        self.opt_live = OptLive::default();
        self.mc_progress = None;
        self.inverse_progress = None;
        self.opt_err = None;
        self.mc_err = None;
        self.rview.live.clear();
        self.rview.live_progress.clear();
        self.messages.push((
            true,
            "the run was stopped: the assistant replaced the model or the results while it was running".into(),
        ));
    }

    /// Starts the study for all active cases (no confirmation: the GUI asks first when up-to-date results exist).
    /// Returns the bottom tab to show when the model has errors.
    pub fn start_run(&mut self) -> Option<BottomTab> {
        let cases = self.active_cases();
        self.start_run_cases(cases)
    }

    /// Starts the study for the specified `cases`, preserving any unmodified existing results for
    /// cases outside `cases`. Returns the bottom tab to show when the model has errors.
    pub fn start_run_cases(&mut self, cases: Vec<usize>) -> Option<BottomTab> {
        if self.running() || self.rt_running() {
            return None;
        }
        self.issues = omp::subassembly::validate(&self.project);
        let errors: Vec<String> = self.issues.iter().filter(|i| i.error).map(|i| i.text(&self.project)).collect();
        if !errors.is_empty() {
            self.messages.push((true, format!("cannot run: {} in the model — see Model check", viewkit::plural(errors.len(), "error"))));
            for e in errors {
                self.messages.push((true, format!("  • {e}")));
            }
            return Some(BottomTab::Checks);
        }
        if cases.is_empty() {
            self.messages.push((
                true,
                "cannot run: no active cases selected — enable at least one case in Case setup or Run setup".into(),
            ));
            return None;
        }
        self.fresh = false;
        let rec_cases = if cases.len() == self.project.cases.cases.len() { None } else { Some(cases.clone()) };
        self.recorder.record(omp::recorder::RecordedAction::RunStudy { cases: rec_cases });

        // Retain unmodified existing case results outside `cases`.
        let max_case = self.project.cases.cases.len().max(1);
        let proj_ref = &self.project;
        let belong = self.results_belong_to_doc();
        let mut retained_fps: BTreeMap<usize, u64> = BTreeMap::new();
        if belong {
            if let Some(res) = Arc::get_mut(&mut self.results) {
                res.retain(|r| {
                    if cases.contains(&r.case) || r.case >= max_case || r.error.is_some() {
                        return false;
                    }
                    let cur_fp = case_run_fingerprint(proj_ref, r.case, RunKind::Regular);
                    if self.case_fingerprints.get(&r.case) == Some(&cur_fp) {
                        retained_fps.insert(r.case, cur_fp);
                        true
                    } else {
                        false
                    }
                });
            } else {
                // Another worker (e.g. background save or render export) holds the previous Arc:
                // clone ONLY cases that actually survive retention instead of duplicating dropped ones.
                let mut kept = Vec::new();
                for r in self.results.iter() {
                    if cases.contains(&r.case) || r.case >= max_case || r.error.is_some() {
                        continue;
                    }
                    let cur_fp = case_run_fingerprint(proj_ref, r.case, RunKind::Regular);
                    if self.case_fingerprints.get(&r.case) == Some(&cur_fp) {
                        retained_fps.insert(r.case, cur_fp);
                        kept.push(r.clone());
                    }
                }
                self.results = Arc::new(kept);
            }
        } else {
            self.results = Arc::new(vec![]);
        }
        self.case_fingerprints = retained_fps;
        if !self.results.is_empty() {
            self.rview.reset(&self.results);
        }
        self.run_case_fps.clear();
        for &ci in &cases {
            self.run_case_fps.insert(ci, case_run_fingerprint(&self.project, ci, RunKind::Regular));
        }
        self.results_rev = self.results_rev.wrapping_add(1);

        let (tx, rx) = channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        let p = self.project.clone();
        let c = self.cancel.clone();
        let run_list = cases.clone();
        std::thread::spawn(move || {
            run::run_cases(&p, &run_list, &c, &tx, true);
            let _ = tx.send(RunMsg::Finished);
        });
        self.rx = Some(rx);
        self.results_project = None;
        self.run_project = Some(self.project.clone());
        self.results_name = self.project.name.clone();
        self.results_gen = Some(self.model_gen);
        self.progress = cases.iter().map(|&i| (i, 0.0)).collect();
        self.run_names = self.project.cases.cases.iter().map(|c| c.name.clone()).collect();
        self.rview.live.clear();
        self.rview.live_progress = self
            .progress
            .iter()
            .map(|p| (self.run_names.get(p.0).cloned().unwrap_or_else(|| format!("Case {}", p.0 + 1)), 0.0))
            .collect();
        if cases.len() < self.project.cases.cases.len() {
            self.messages.push((
                false,
                format!(
                    "running {} of '{}' ({}) …",
                    viewkit::plural(cases.len(), "case"),
                    self.project.name,
                    self.project.study.kind.name()
                ),
            ));
        } else {
            self.messages
                .push((false, format!("running '{}' ({}) …", self.project.name, self.project.study.kind.name())));
        }
        None
    }

    fn validate_for_run(&mut self, what: &str) -> Option<BottomTab> {
        self.issues = omp::subassembly::validate(&self.project);
        let errors: Vec<String> = self.issues.iter().filter(|i| i.error).map(|i| i.text(&self.project)).collect();
        if !errors.is_empty() {
            self.messages
                .push((true, format!("cannot run {what}: {} in the model — see Model check", viewkit::plural(errors.len(), "error"))));
            for e in errors {
                self.messages.push((true, format!("  • {e}")));
            }
            return Some(BottomTab::Checks);
        }
        None
    }

    fn retain_unmodified_opt_results(&mut self, rerunning: &[usize]) {
        let max_case = self.project.cases.cases.len().max(1);
        let proj_ref = &self.project;
        let mut retained_fps = BTreeMap::new();
        self.opt_results.retain(|r| {
            if rerunning.contains(&r.case) || r.case >= max_case {
                return false;
            }
            let Some(&stored) = self.opt_case_fingerprints.get(&r.case) else {
                return false;
            };
            let matches_opt = stored == case_run_fingerprint(proj_ref, r.case, RunKind::Optimization);
            let matches_doe = stored == case_run_fingerprint(proj_ref, r.case, RunKind::Doe);
            if matches_opt || matches_doe {
                retained_fps.insert(r.case, stored);
                true
            } else {
                false
            }
        });
        self.opt_case_fingerprints = retained_fps;
        self.opt_result = self.opt_results.first().cloned();
        self.results_rev = self.results_rev.wrapping_add(1);
    }

    /// Launches a Design of Experiments (DOE) run across `cases`, preserving unmodified existing
    /// optimization / DOE results for cases outside `cases`.
    pub fn start_doe_cases(&mut self, cases: Vec<usize>) -> Option<BottomTab> {
        if self.running() || self.rt_running() {
            return None;
        }
        if let Some(b) = self.validate_for_run("DOE") {
            return Some(b);
        }
        let Some(opt) = self.project.opt.clone() else {
            let msg = "cannot run DOE: no design variables configured — add at least one DesignVar in PINN & surrogates / Optimization setup, or switch Run mode to Study".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        };
        if opt.vars.is_empty() {
            let msg = "cannot run DOE: add at least one DesignVar in PINN & surrogates / Optimization setup first".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        }
        if cases.is_empty() {
            let msg = "cannot run DOE: no active cases selected — enable at least one case in Case setup or Run setup".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        }
        self.retain_unmodified_opt_results(&cases);
        self.opt_run_fps.clear();
        for &ci in &cases {
            self.opt_run_fps.insert(ci, case_run_fingerprint(&self.project, ci, RunKind::Doe));
        }

        self.fresh = false;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.opt_cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let err_slot = Arc::new(std::sync::Mutex::new(None));
        let err_c = err_slot.clone();
        let p = self.project.clone();
        let c = self.opt_cancel.clone();
        let run_list = cases.clone();
        let total = opt.settings.doe_samples.max(1).min(opt.settings.max_evals.max(1));
        let first_case = cases[0];
        let first_name = case_display_name(&self.project, first_case);
        self.opt_progress = Some((0, total, "DOE".into()));
        self.opt_live = OptLive::start_for_case(&opt, "DOE", first_case, first_name);
        self.progress = vec![(0, 0.0)];
        self.opt_err = Some(err_slot);
        self.opt_rx = Some(rx);
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                if let Err(e) = omp::opt::run_doe_cases(&p, &run_list, &c, Some(&tx)) {
                    *err_c.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                }
            })
            .ok();
        if cases.len() > 1 {
            self.messages.push((
                false,
                format!("running DOE ({total} samples/case across {} cases) on '{}' …", cases.len(), self.project.name),
            ));
        } else {
            self.messages.push((false, format!("running DOE ({total} samples) on '{}' …", self.project.name)));
        }
        // the Design Space view fills in with the candidates as they finish
        if self.workspace == Workspace::Optimize {
            self.opt_sub = OptSubView::Designs;
        } else {
            self.view = View::Results;
            self.rview.tab = results::RTab::DesignSpace;
        }
        None
    }

    /// Launches parametric optimization across `cases`, preserving unmodified existing
    /// optimization / DOE results for cases outside `cases`.
    pub fn start_optimization_cases(&mut self, cases: Vec<usize>) -> Option<BottomTab> {
        if self.running() || self.rt_running() {
            return None;
        }
        if let Some(b) = self.validate_for_run("optimization") {
            return Some(b);
        }
        let Some(opt) = self.project.opt.clone() else {
            let msg = "cannot run optimization: no optimization setup configured".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        };
        if opt.vars.is_empty() || opt.objectives.is_empty() {
            let msg = "cannot run optimization: add at least one DesignVar and one Objective".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        }
        if cases.is_empty() {
            let msg = "cannot run optimization: no active cases selected — enable at least one case in Case setup or Run setup".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        }
        self.retain_unmodified_opt_results(&cases);
        self.opt_run_fps.clear();
        for &ci in &cases {
            self.opt_run_fps.insert(ci, case_run_fingerprint(&self.project, ci, RunKind::Optimization));
        }

        self.fresh = false;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.opt_cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let err_slot = Arc::new(std::sync::Mutex::new(None));
        let err_c = err_slot.clone();
        let p = self.project.clone();
        let c = self.opt_cancel.clone();
        let run_list = cases.clone();
        let total = opt.settings.max_evals.max(1);
        let first_case = cases[0];
        let first_name = case_display_name(&self.project, first_case);
        self.opt_progress = Some((0, total, "Optimization".into()));
        self.opt_live = OptLive::start_for_case(&opt, "Optimization", first_case, first_name);
        self.progress = vec![(0, 0.0)];
        self.opt_err = Some(err_slot);
        self.opt_rx = Some(rx);
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                if let Err(e) = omp::opt::run_optimization_cases(&p, &run_list, &c, Some(&tx)) {
                    *err_c.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                }
            })
            .ok();
        if cases.len() > 1 {
            self.messages.push((
                false,
                format!(
                    "running optimization (budget {total} evals/case across {} cases) on '{}' …",
                    cases.len(),
                    self.project.name
                ),
            ));
        } else {
            self.messages
                .push((false, format!("running optimization (budget {total} evals) on '{}' …", self.project.name)));
        }
        // the Design Space view fills in with the candidates as they finish
        if self.workspace == Workspace::Optimize {
            self.opt_sub = OptSubView::Designs;
        } else {
            self.view = View::Results;
            self.rview.tab = results::RTab::DesignSpace;
        }
        None
    }

    /// Launches Monte Carlo UQ across `cases`, preserving unmodified existing Monte Carlo results
    /// for cases outside `cases`.
    pub fn start_monte_carlo_cases(&mut self, cases: Vec<usize>) -> Option<BottomTab> {
        if self.running() || self.rt_running() {
            return None;
        }
        if let Some(b) = self.validate_for_run("Monte Carlo") {
            return Some(b);
        }
        let Some(mc) = self.project.mc.clone() else {
            let msg = "cannot run Monte Carlo: no MC setup configured".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        };
        if mc.vars.is_empty() {
            let msg = "cannot run Monte Carlo: add at least one UncertainVar".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        }
        if cases.is_empty() {
            let msg = "cannot run Monte Carlo: no active cases selected — enable at least one case in Case setup or Run setup".to_string();
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        }

        // Retain unmodified existing Monte Carlo results outside `cases`.
        let max_case = self.project.cases.cases.len().max(1);
        let proj_ref = &self.project;
        let mut retained_fps = BTreeMap::new();
        self.mc_results.retain(|r| {
            if cases.contains(&r.case) || r.case >= max_case {
                return false;
            }
            let cur_fp = case_run_fingerprint(proj_ref, r.case, RunKind::MonteCarlo);
            if self.mc_case_fingerprints.get(&r.case) == Some(&cur_fp) {
                retained_fps.insert(r.case, cur_fp);
                true
            } else {
                false
            }
        });
        self.mc_case_fingerprints = retained_fps;
        self.mc_result = self.mc_results.first().cloned();
        self.mc_run_fps.clear();
        for &ci in &cases {
            self.mc_run_fps.insert(ci, case_run_fingerprint(&self.project, ci, RunKind::MonteCarlo));
        }
        self.results_rev = self.results_rev.wrapping_add(1);

        self.fresh = false;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.mc_cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let err_slot = Arc::new(std::sync::Mutex::new(None));
        let err_c = err_slot.clone();
        let p = self.project.clone();
        let c = self.mc_cancel.clone();
        let run_list = cases.clone();
        let total = mc.settings.n_samples.max(1);
        self.mc_progress = Some((0, total, "Monte Carlo".into()));
        self.progress = vec![(0, 0.0)];
        self.mc_err = Some(err_slot);
        self.mc_rx = Some(rx);
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                if let Err(e) = omp::opt::run_monte_carlo_cases(&p, &run_list, &c, Some(&tx)) {
                    *err_c.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                }
            })
            .ok();
        if cases.len() > 1 {
            self.messages.push((
                false,
                format!(
                    "running Monte Carlo ({total} samples/case across {} cases) on '{}' …",
                    cases.len(),
                    self.project.name
                ),
            ));
        } else {
            self.messages.push((false, format!("running Monte Carlo ({total} samples) on '{}' …", self.project.name)));
        }
        None
    }

    /// Launches the inverse analysis problem in `self.project.inverse` on a background thread.
    pub fn start_inverse(&mut self) -> Option<BottomTab> {
        if self.running() || self.rt_running() {
            return None;
        }
        let Some(setup) = self.project.inverse.clone() else {
            let msg = "cannot run inverse analysis: configure sensors and unknowns in the Inverse workspace first"
                .to_string();
            self.inverse_error = Some(msg.clone());
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        };
        if let Err(e) = omp::opt::inverse::validate_inverse_setup(Some(&self.project), &setup) {
            self.inverse_error = Some(e.clone());
            let msg = format!("cannot run inverse analysis: {e}");
            self.alert = Some(msg.clone());
            self.messages.push((true, msg));
            return Some(BottomTab::Messages);
        }
        // Only require a clean OpenMultiPhysics model when the inverse setup couples to the project
        // rather than solving a standalone PDE specification.
        if setup.pde.is_none()
            && let Some(b) = self.validate_for_run("inverse analysis")
        {
            return Some(b);
        }

        self.fresh = false;
        self.inverse_error = None;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.inverse_cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel::<InverseThreadMsg>();
        let (ptx, prx) = channel::<InverseMsg>();
        let tx_prog = tx.clone();
        std::thread::spawn(move || {
            while let Ok(msg) = prx.recv() {
                if tx_prog.send(InverseThreadMsg::Progress(msg)).is_err() {
                    break;
                }
            }
        });
        let proj = self.project.clone();
        let cancel = self.inverse_cancel.clone();
        let method_lbl = setup.settings.method.label().to_string();
        let total = setup.settings.max_evals.max(1);
        let n_sens = setup.sensors.len();
        let n_unk = setup.unknowns.len();
        self.inverse_progress = Some((0, total, None, format!("Starting {method_lbl}")));
        self.progress = vec![(0, 0.0)];
        self.inverse_rx = Some(rx);
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                let res = omp::opt::inverse::solve_inverse(Some(&proj), &setup, &cancel, Some(&ptx));
                drop(ptx);
                let _ = tx.send(InverseThreadMsg::Done(res));
            })
            .ok();
        self.messages.push((
            false,
            format!(
                "solving inverse problem ({method_lbl}: {}, {}) on '{}' …",
                viewkit::plural(n_sens, "sensor"),
                viewkit::plural(n_unk, "unknown"),
                self.project.name
            ),
        ));
        None
    }

    /// All per-case optimization / DOE results to show in Design Space, merging any currently running
    /// case's live partial result into `self.opt_results` (sorted by `.case`).
    pub fn shown_opt_results(&self) -> Vec<Arc<OptimizationResult>> {
        let mut out = self.opt_results.clone();
        if self.opt_rx.is_some()
            && let Some(live) = &self.opt_live.result
        {
            match out.iter().position(|r| r.case == live.case) {
                Some(i) => out[i] = live.clone(),
                None => {
                    out.push(live.clone());
                    out.sort_by_key(|r| r.case);
                }
            }
        }
        out
    }

    fn find_opt_for_case(&self, case: usize) -> Option<Arc<OptimizationResult>> {
        let list = self.shown_opt_results();
        list.iter().find(|o| o.case == case).cloned().or_else(|| list.into_iter().next())
    }

    fn candidate_case_overrides(
        &self,
        case: usize,
        cand_idx: usize,
    ) -> Option<(usize, Vec<(String, f64)>, Vec<String>)> {
        let opt = self.find_opt_for_case(case)?;
        let cand = opt.candidates.get(cand_idx)?;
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
                } else if self
                    .project
                    .cases
                    .params
                    .iter()
                    .find(|p| p.name == *name)
                    .is_none_or(|p| p.unit.trim().is_empty())
                {
                    raw * uf.factor + uf.offset
                } else {
                    raw
                }
            } else {
                raw
            };
            out.push((name.clone(), converted));
        }
        Some((cand.id, out, opt.var_units.clone()))
    }

    /// Writes candidate `cand` (from optimization case `case`) into Case Setup case `case` (undoable).
    pub fn apply_candidate(&mut self, case: usize, cand: usize) {
        let Some((cand_id, overrides, src_units)) = self.candidate_case_overrides(case, cand) else { return };
        self.commit();
        if self.project.cases.cases.is_empty() {
            self.project.cases.add_case();
        }
        let ci = case.min(self.project.cases.cases.len() - 1);
        let ncase = self.project.cases.cases.len();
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

    /// Appends a new Case Setup column initialized from `case` with candidate `cand`'s design variables.
    pub fn add_candidate_as_case(&mut self, case: usize, cand: usize) {
        let Some((cand_id, overrides, src_units)) = self.candidate_case_overrides(case, cand) else { return };
        self.commit();
        let src_ci = case.min(self.project.cases.cases.len().saturating_sub(1));
        self.project.cases.add_case();
        let ci = self.project.cases.cases.len() - 1;
        // Initialize non-design parameters from the source case `src_ci`.
        for p in &mut self.project.cases.params {
            if src_ci < p.values.len() && ci < p.values.len() {
                p.values[ci] = p.values[src_ci];
            }
        }
        for p in &mut self.project.cases.choice_params {
            if src_ci < p.values.len() && ci < p.values.len() {
                p.values[ci] = p.values[src_ci].clone();
            }
        }
        let base_name = format!("Opt #{cand_id}");
        let mut name = base_name.clone();
        let mut suffix = 2usize;
        while self.project.cases.cases[..ci].iter().any(|c| c.name == name) {
            name = format!("{base_name} ({suffix})");
            suffix += 1;
        }
        self.project.cases.cases[ci].name = name.clone();
        let ncase = self.project.cases.cases.len();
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

    /// Re-runs candidate `cand` (from optimization case `case`) with `EvalMode::Full` and streams
    /// full 3D/CFD results into `self.rx`.
    pub fn inspect_candidate_full(&mut self, case: usize, cand: usize) {
        if self.running() || self.rt_running() {
            return;
        }
        let Some((cand_id, overrides, _)) = self.candidate_case_overrides(case, cand) else { return };
        if self.validate_for_run("full candidate inspection").is_some() {
            return;
        }
        let mut proj = omp::opt::project_for_case(&self.project, case);
        proj.cases = proj.cases.with_overrides(0, &overrides);
        let case_label = format!("Opt #{cand_id}");
        proj.cases.cases[0].name = case_label.clone();
        proj.cases.cases[0].active = true;

        self.fresh = false;
        let (tx, rx) = channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        let c = self.cancel.clone();
        std::thread::Builder::new().stack_size(64 << 20).spawn(move || run::run_all_live(proj, c, tx, true)).ok();
        self.rx = Some(rx);
        self.results = Arc::new(vec![]);
        self.results_project = None;
        self.run_project = None;
        self.case_fingerprints.clear();
        self.run_case_fps.clear();
        self.results_rev = self.results_rev.wrapping_add(1);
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
                    if !self.preview_view.fitted || self.preview.as_ref().map(|q| q.visuals.is_empty()).unwrap_or(true)
                    {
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
            && t.elapsed() > Duration::from_millis(350)
        {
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
            self.inverse_cancel.store(true, Ordering::Relaxed);
        }
        if let Some(rx) = &self.opt_rx {
            let mut finished_done = false;
            let mut disconnected = false;
            let mut finished_cases: Vec<OptimizationResult> = Vec::new();
            loop {
                match rx.try_recv() {
                    Ok(OptMsg::CaseStarted { case, case_name, case_pos, case_total }) => {
                        self.opt_live.reset_for_case(case, case_name.clone());
                        if case_total > 1 {
                            self.messages.push((
                                false,
                                format!(
                                    "starting {} [{}/{}]: '{case_name}'",
                                    self.opt_live.method,
                                    case_pos + 1,
                                    case_total
                                ),
                            ));
                        }
                    }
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
                    Ok(OptMsg::CaseDone(res)) => {
                        if self.opt_live.case == res.case {
                            self.opt_live.cands.clear();
                            self.opt_live.result = None;
                            self.opt_live.dirty = false;
                        }
                        finished_cases.push(*res);
                    }
                    Ok(OptMsg::Done(_)) => finished_done = true,
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            let cancelled = self.opt_cancel.load(Ordering::Relaxed);
            for mut res in finished_cases {
                res.peer_cases.clear();
                let ci = res.case;
                let cname = res.case_name.clone();
                let n = res.candidates.len();
                let method = res.method_used.clone();
                let was_stopped = res.stopped_reason.as_deref() == Some("cancelled");
                self.design_log.extend(res.log.iter().cloned());
                let arc = Arc::new(res);
                self.merge_opt_result(arc.clone());
                if !cancelled
                    && !was_stopped
                    && let Some(fp) = self.opt_run_fps.remove(&ci)
                {
                    self.opt_case_fingerprints.insert(ci, fp);
                }
                self.rview.opt_view.sync_opt(Some(arc.as_ref()));
                if !cname.is_empty() {
                    self.messages.push((false, format!("{method} finished for '{cname}' ({n} candidate(s))")));
                } else {
                    self.messages.push((false, format!("{method} finished ({n} candidate(s))")));
                }
            }
            if !finished_done && !disconnected && self.opt_live.rebuild() {
                // first partial result: the Design Space view picks its axes and selection
                self.rview.opt_view.sync_opt(self.opt_live.result.as_deref());
            }
            if finished_done {
                self.opt_live = OptLive::default();
                self.opt_rx = None;
                self.opt_progress = None;
                self.opt_err = None;
                self.opt_run_fps.clear();
                self.progress.clear();
                self.results_rev = self.results_rev.wrapping_add(1);
                if self.workspace == Workspace::Optimize {
                    self.opt_sub = OptSubView::Designs;
                } else {
                    self.view = View::Results;
                    self.rview.tab = results::RTab::DesignSpace;
                }
            } else if disconnected {
                self.opt_rx = None;
                self.opt_progress = None;
                self.opt_live = OptLive::default();
                self.opt_run_fps.clear();
                self.progress.clear();
                self.results_rev = self.results_rev.wrapping_add(1);
                if let Some(slot) = self.opt_err.take()
                    && let Some(err) = slot.lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    let msg = format!("optimization / DOE failed: {err}");
                    self.alert = Some(msg.clone());
                    self.messages.push((true, msg));
                }
            }
        }
        if let Some(rx) = &self.mc_rx {
            let mut finished_done = false;
            let mut disconnected = false;
            let mut finished_cases: Vec<MonteCarloResult> = Vec::new();
            loop {
                match rx.try_recv() {
                    Ok(McMsg::CaseStarted { case_name, case_pos, case_total, .. }) => {
                        if case_total > 1 {
                            self.messages.push((
                                false,
                                format!("starting Monte Carlo [{}/{}]: '{case_name}'", case_pos + 1, case_total),
                            ));
                        }
                    }
                    Ok(McMsg::Progress { done, total, stage }) => {
                        self.mc_progress = Some((done, total, stage));
                        self.progress = vec![(0, done as f32 / total.max(1) as f32)];
                    }
                    Ok(McMsg::CaseDone(res)) => finished_cases.push(*res),
                    Ok(McMsg::Done(_)) => finished_done = true,
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            let cancelled = self.mc_cancel.load(Ordering::Relaxed);
            for mut res in finished_cases {
                res.peer_cases.clear();
                let ci = res.case;
                let cname = res.case_name.clone();
                let n = res.samples_x.len();
                let pf = res.pf;
                let was_stopped = res.stopped_reason.as_deref() == Some("cancelled");
                self.design_log.push(DesignLogEntry {
                    timestamp: format!("{:.2}s", res.wall_time),
                    stage: if cname.is_empty() { "Monte Carlo".into() } else { format!("Monte Carlo ({cname})") },
                    summary: format!(
                        "Evaluated {n} samples (Pf = {:.3}%, β = {:.2})",
                        pf * 100.0,
                        res.reliability_beta
                    ),
                    verified: true,
                });
                let arc = Arc::new(res);
                self.merge_mc_result(arc.clone());
                if !cancelled
                    && !was_stopped
                    && let Some(fp) = self.mc_run_fps.remove(&ci)
                {
                    self.mc_case_fingerprints.insert(ci, fp);
                }
                self.rview.opt_view.sync_mc(Some(arc.as_ref()));
                if !cname.is_empty() {
                    self.messages.push((
                        false,
                        format!("Monte Carlo finished for '{cname}' ({n} sample(s), Pf = {:.3}%)", pf * 100.0),
                    ));
                } else {
                    self.messages
                        .push((false, format!("Monte Carlo finished ({n} sample(s), Pf = {:.3}%)", pf * 100.0)));
                }
            }
            if finished_done {
                self.mc_rx = None;
                self.mc_progress = None;
                self.mc_err = None;
                self.mc_run_fps.clear();
                self.progress.clear();
                self.results_rev = self.results_rev.wrapping_add(1);
                if self.workspace == Workspace::Optimize {
                    self.opt_sub = OptSubView::Uncertainty;
                } else {
                    self.view = View::Results;
                    self.rview.tab = results::RTab::DesignSpace;
                }
            } else if disconnected {
                self.mc_rx = None;
                self.mc_progress = None;
                self.mc_run_fps.clear();
                self.progress.clear();
                self.results_rev = self.results_rev.wrapping_add(1);
                if let Some(slot) = self.mc_err.take()
                    && let Some(err) = slot.lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    let msg = format!("Monte Carlo failed: {err}");
                    self.alert = Some(msg.clone());
                    self.messages.push((true, msg));
                }
            }
        }
        if let Some(rx) = &self.inverse_rx {
            let mut finished: Option<Result<InverseResult, String>> = None;
            let mut disconnected = false;
            loop {
                match rx.try_recv() {
                    Ok(InverseThreadMsg::Progress(InverseMsg::Progress { done, total, loss, stage })) => {
                        self.inverse_progress = Some((done, total, loss, stage));
                        self.progress = vec![(0, done as f32 / total.max(1) as f32)];
                    }
                    Ok(InverseThreadMsg::Done(res)) => {
                        finished = Some(res);
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if let Some(res) = finished {
                self.inverse_rx = None;
                self.inverse_progress = None;
                self.progress.clear();
                match res {
                    Ok(inv_res) => {
                        let summary = format!(
                            "inverse analysis finished ({}): {} evals, misfit = {:.3e}, chi2/M = {:.3}, {:.2} s",
                            inv_res.method_used,
                            inv_res.evals,
                            inv_res.total_misfit,
                            inv_res.chi2_reduced,
                            inv_res.wall_time
                        );
                        self.messages.push((false, summary));
                        for est in &inv_res.estimates {
                            let unit_s = if est.unit.is_empty() { String::new() } else { format!(" {}", est.unit) };
                            self.messages.push((
                                false,
                                format!("  {} = {:.5e} +/- {:.2e}{unit_s}", est.name, est.value, est.std_err),
                            ));
                        }
                        self.inverse_result = Some(Arc::new(inv_res));
                        self.inverse_error = None;
                        self.results_rev = self.results_rev.wrapping_add(1);
                        self.set_workspace(Workspace::Inverse);
                        self.inverse_sub = InverseSubView::Results;
                    }
                    Err(e) => {
                        self.inverse_error = Some(e.clone());
                        self.messages.push((true, format!("inverse analysis failed: {e}")));
                    }
                }
            } else if disconnected {
                self.inverse_rx = None;
                self.inverse_progress = None;
                self.progress.clear();
                self.messages.push((true, "inverse analysis worker stopped unexpectedly".into()));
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
                    self.saved_results_rev = job.results_rev;
                    self.saved_rev = self.saved_rev.wrapping_add(1);
                    self.dirty_flag = self.dirty();
                    self.dirty_cache = Some((self.geom_rev, self.saved_rev));
                    self.just_saved = Some(job.path);
                }
                Ok(Err(e)) => {
                    self.fail(format!("Could not save {}: {e}", job.path.display()));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.save_job = Some(job);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.fail(format!(
                        "Could not save {}: the background writer stopped unexpectedly",
                        job.path.display()
                    ));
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
                    match res.iter().position(|x| x.case == r.case) {
                        Some(i) => res[i] = *r,
                        None => {
                            let at = res.iter().position(|x| x.case > r.case).unwrap_or(res.len());
                            res.insert(at, *r);
                        }
                    }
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
                    let case_idx = r.case;
                    let ok = r.error.is_none();
                    // log lines were streamed already; a failure is repeated in red with its full text
                    if let Some(e) = &r.error {
                        self.messages.push((true, format!("{}: {e}", r.case_name)));
                    }
                    if let Some(p) = self.progress.iter_mut().find(|p| p.0 == case_idx) {
                        p.1 = 1.0;
                    }
                    // the final result replaces the partial one of the case (kept sorted by case index)
                    let res = Arc::make_mut(&mut self.results);
                    match res.iter().position(|x| x.case == case_idx) {
                        Some(i) => res[i] = *r,
                        None => {
                            let at = res.iter().position(|x| x.case > case_idx).unwrap_or(res.len());
                            res.insert(at, *r);
                        }
                    }
                    if ok
                        && !self.cancel.load(Ordering::Relaxed)
                        && let Some(fp) = self.run_case_fps.remove(&case_idx)
                    {
                        self.case_fingerprints.insert(case_idx, fp);
                        self.results_rev = self.results_rev.wrapping_add(1);
                    }
                }
                RunMsg::Finished => finished = true,
            }
        }
        self.rview.live_progress =
            self.progress.iter().map(|p| (self.run_names.get(p.0).cloned().unwrap_or_default(), p.1)).collect();
        if finished {
            self.rx = None;
            if !self.results.windows(2).all(|w| w[0].case <= w[1].case) {
                Arc::make_mut(&mut self.results).sort_by_key(|r| r.case);
            }
            self.rview.reset(&self.results);
            // a stopped or failed run is not "calculated": running again does not ask
            let complete = !self.cancel.load(Ordering::Relaxed) && self.results.iter().any(|r| r.error.is_none());
            self.results_project = if complete { self.run_project.take() } else { None };
            self.run_project = None;
            self.run_case_fps.clear();
            self.results_rev = self.results_rev.wrapping_add(1);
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
            if self.results.iter().any(|r| r.error.is_none() || r.sample_count() > 0) {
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
        // Persist any live edits in the embedded CAD editor before saving.
        if super::cad_workspace::persist_cad_doc(self) {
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
                crate::app::viewkit::save_dialog("Model with results (HDF5 / VTKHDF)", &["ompr", "vtkhdf", "h5", "hdf5"], format!("{base}.ompr"))
            } else {
                crate::app::viewkit::save_dialog("OpenMultiPhysics model", &["omp.json", "json"], format!("{base}.omp.json"))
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
                self.fail(format!("Not saved: {} already exists", path.display()));
                return SaveOutcome::CancelledOrFailed;
            }
        }
        if is_default_project_name(&self.project.name)
            && let Some(stem) = file_model_name(&path)
        {
            self.project.name = stem;
        }
        // Always persist the active workflow so reopening this model restores the same workspace.
        self.project.workflow = Some(self.workflow.to_model());
        self.base.workflow = self.project.workflow;
        let ompr = is_ompr(&path);
        // results are only stored if they belong to this model (tracked by generation, not model name)
        let include_res = ompr && !self.running() && self.results_belong_to_doc();
        let opt_arc = if ompr && !self.running() && !self.opt_results.is_empty() {
            let mut primary = (*self.opt_results[0]).clone();
            primary.peer_cases = self.opt_results[1..].iter().map(|r| (**r).clone()).collect();
            Some(Arc::new(primary))
        } else {
            None
        };
        let mc_arc = if ompr && !self.running() && !self.mc_results.is_empty() {
            let mut primary = (*self.mc_results[0]).clone();
            primary.peer_cases = self.mc_results[1..].iter().map(|r| (**r).clone()).collect();
            Some(Arc::new(primary))
        } else {
            None
        };
        if ompr && !include_res && !self.results.is_empty() {
            self.messages.push((
                true,
                if self.running() {
                    "the run is still in progress: the partial results were not saved"
                } else {
                    "the results belong to another model and were not saved"
                }
                .into(),
            ));
        }

        if ompr {
            let n = if include_res { self.results.len() } else { 0 };
            let mut parts = Vec::new();
            if n > 0 {
                parts.push(viewkit::plural(n, "result case"));
            }
            if opt_arc.is_some() {
                if self.opt_results.len() > 1 {
                    parts.push(format!("optimization results ({} cases)", self.opt_results.len()));
                } else {
                    parts.push("optimization results".into());
                }
            }
            if mc_arc.is_some() {
                if self.mc_results.len() > 1 {
                    parts.push(format!("Monte Carlo results ({} cases)", self.mc_results.len()));
                } else {
                    parts.push("Monte Carlo results".into());
                }
            }
            // Zero-copy Arc clone of results so the UI thread never blocks or duplicates gigabytes.
            let res_arc = include_res.then(|| Arc::clone(&self.results));
            let saved_project = self.project.clone();
            let proj_for_bg = saved_project.clone();
            let path_for_bg = path.clone();
            let (tx, rx) = channel();
            let spawn_res = std::thread::Builder::new().name("omp-save".into()).spawn(move || {
                let res_slice = Some(res_arc.as_deref().map(|v| v.as_slice()).unwrap_or(&[]));
                let out =
                    run::save_file_full(&path_for_bg, &proj_for_bg, res_slice, opt_arc.as_deref(), mc_arc.as_deref());
                let _ = tx.send(out);
            });
            match spawn_res {
                Ok(_) => {
                    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("model.ompr");
                    self.messages.push((false, format!("saving {fname} in background…")));
                    let results_rev = self.results_rev;
                    self.save_job = Some(SaveJob { path, saved_project, results_rev, parts, rx });
                    SaveOutcome::StartedAsync
                }
                Err(e) => {
                    self.fail(format!("Could not save {}: {e}", path.display()));
                    SaveOutcome::CancelledOrFailed
                }
            }
        } else {
            match run::save_file_full(&path, &self.project, None, None, None) {
                Ok(()) => {
                    self.messages.push((false, format!("saved {}", path.display())));
                    self.path = Some(path.clone());
                    self.saved = self.project.clone();
                    self.saved_results_rev = self.results_rev;
                    self.saved_rev = self.saved_rev.wrapping_add(1);
                    self.dirty_flag = false;
                    self.dirty_cache = Some((self.geom_rev, self.saved_rev));
                    SaveOutcome::Saved(path)
                }
                Err(e) => {
                    self.fail(format!("Could not save {}: {e}", path.display()));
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
        self.inverse_cancel.store(true, Ordering::Relaxed);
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
        if let Some(rx) = self.inverse_rx.take() {
            idle &= super::wait_worker(&rx, |m| matches!(m, InverseThreadMsg::Done(_)), Duration::from_secs(3));
        }
        if let Some(rx) = self.preview_rx.take() {
            idle &= super::wait_worker(&rx, |_| true, Duration::from_secs(3));
        }
        idle
    }
}

/// True when `name` is empty or the unedited default `"untitled"` placeholder.
fn is_default_project_name(name: &str) -> bool {
    let n = name.trim();
    n.is_empty() || n.eq_ignore_ascii_case("untitled")
}

/// Extracts the model name from a saved file path, stripping `.omp.json` or a single extension.
fn file_model_name(path: &Path) -> Option<String> {
    let fname = path.file_name()?.to_str()?.trim();
    if fname.is_empty() {
        return None;
    }
    let lower = fname.to_ascii_lowercase();
    let stem = if lower.ends_with(".omp.json") {
        &fname[..fname.len() - ".omp.json".len()]
    } else {
        path.file_stem().and_then(|s| s.to_str()).unwrap_or(fname)
    };
    let stem = stem.trim();
    (!stem.is_empty()).then(|| stem.to_string())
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
    pub case: usize,
    pub case_name: String,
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
    fn start_for_case(setup: &OptSetup, method: &str, case: usize, case_name: String) -> Self {
        OptLive {
            setup: Some(setup.clone()),
            method: method.into(),
            case,
            case_name,
            started: Some(Instant::now()),
            stage: method.into(),
            ..Default::default()
        }
    }

    fn reset_for_case(&mut self, case: usize, case_name: String) {
        let setup = self.setup.clone();
        let method = self.method.clone();
        *self = OptLive {
            setup,
            method: method.clone(),
            case,
            case_name,
            started: Some(Instant::now()),
            stage: method,
            ..Default::default()
        };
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
        if let Ok(mut r) = omp::opt::partial_opt_result(setup, &self.method, self.cands.clone(), wall) {
            r.case = self.case;
            r.case_name = self.case_name.clone();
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
                    .map(|(o, v)| {
                        if o.unit.is_empty() {
                            format!("{} = {}", o.name, super::viewkit::fmt2(*v))
                        } else {
                            format!("{} = {} {}", o.name, super::viewkit::fmt2(*v), o.unit)
                        }
                    })
                    .collect();
                let feas = if c.feasible || setup.constraints.is_empty() {
                    String::new()
                } else {
                    format!(" (infeasible, violation {})", super::viewkit::fmt2(c.max_violation))
                };
                (false, format!("  eval {n} (#{}): {}{feas}", c.id, objs.join(", ")))
            }
        })
    }
}

/// Editing state of a document, tested without a window: the undo history, the canvas operations
/// that change the project, and the conversion of typed attribute values. Every operation is
/// followed by an undo that must restore the previous project exactly.
#[cfg(test)]
mod edit_state_tests {
    use super::super::numfield;
    use super::*;
    use omp::model::Value;

    /// Whole-model fingerprint: structural equality plus the serialized form, which also tells apart
    /// values that compare equal as floats (-0.0 and 0.0) and so pins "bit for bit".
    fn fingerprint(p: &Project) -> String {
        serde_json::to_string(p).expect("project serializes")
    }

    fn assert_same(a: &Project, b: &Project, what: &str) {
        assert_eq!(a, b, "{what}: projects differ");
        assert_eq!(fingerprint(a), fingerprint(b), "{what}: serialized projects differ");
    }

    /// An edit that is finished: applies `f` and puts it in the history.
    fn edit(doc: &mut Doc, f: impl FnOnce(&mut Doc)) {
        f(doc);
        doc.touch();
        doc.commit();
    }

    /// Two bodies and a ground, `A` and `B` wired to each other and `A` to the ground.
    fn small_model() -> (Doc, u32, u32, u32) {
        let mut p = Project::default();
        let a = p.add("body", [0.0, 0.0]);
        let b = p.add("body", [200.0, 0.0]);
        let g = p.add("ground", [0.0, 150.0]);
        assert!(p.connect((a, "frame"), (b, "frame")));
        assert!(p.connect((a, "frame"), (g, "frame")));
        (Doc::new(p, None), a, b, g)
    }

    #[test]
    fn commit_undo_redo_restore_the_states_exactly() {
        let mut doc = Doc::new(Project::default(), None);
        let s0 = doc.project.clone();
        assert!(!doc.dirty() && !doc.can_undo());

        let a = doc.project.add("body", [10.0, 20.0]);
        assert!(doc.dirty(), "an edit makes the model differ from the saved one");
        assert!(doc.can_undo(), "an edit not yet committed can be undone");
        doc.commit();
        let s1 = doc.project.clone();
        assert_eq!((doc.undo.len(), doc.redo.len()), (1, 0));
        assert_eq!(doc.base, doc.project);

        edit(&mut doc, |d| {
            d.project.rename(a, "Mass");
        });
        let s2 = doc.project.clone();
        assert_eq!(doc.undo.len(), 2);

        doc.undo();
        assert_same(&doc.project, &s1, "undo of the rename");
        assert_eq!((doc.undo.len(), doc.redo.len()), (1, 1));
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the add");
        assert!(!doc.dirty(), "back at the saved state the model is clean");
        assert!(!doc.can_undo());
        assert_eq!(doc.redo.len(), 2);
        doc.undo();
        assert_same(&doc.project, &s0, "undo with nothing to undo");

        doc.redo();
        assert_same(&doc.project, &s1, "redo of the add");
        assert!(doc.dirty());
        doc.redo();
        assert_same(&doc.project, &s2, "redo of the rename");
        assert_eq!(doc.project.comp(a).unwrap().name, "Mass");
        assert!(doc.redo.is_empty());
        doc.redo();
        assert_same(&doc.project, &s2, "redo with nothing to redo");
    }

    #[test]
    fn a_commit_without_change_adds_no_step() {
        let mut doc = Doc::new(Project::default(), None);
        doc.commit();
        doc.commit();
        assert!(doc.undo.is_empty());
        edit(&mut doc, |d| {
            d.project.add("ground", [0.0, 0.0]);
        });
        doc.commit();
        assert_eq!(doc.undo.len(), 1);
    }

    #[test]
    fn a_new_edit_clears_the_redo_history() {
        let mut doc = Doc::new(Project::default(), None);
        edit(&mut doc, |d| {
            d.project.add("body", [0.0, 0.0]);
        });
        edit(&mut doc, |d| {
            d.project.add("ground", [0.0, 100.0]);
        });
        doc.undo();
        assert_eq!(doc.redo.len(), 1);
        let after_undo = doc.project.clone();
        edit(&mut doc, |d| {
            d.project.add("floor", [300.0, 0.0]);
        });
        assert!(doc.redo.is_empty(), "the undone state is gone after a different edit");
        assert_eq!(doc.project.components.len(), 2);
        assert_eq!(doc.project.components[1].kind, "floor");
        doc.undo();
        assert_same(&doc.project, &after_undo, "undo of the edit that replaced the redo branch");
    }

    #[test]
    fn undo_takes_back_an_edit_that_was_not_committed_yet() {
        let mut doc = Doc::new(Project::default(), None);
        edit(&mut doc, |d| {
            d.project.add("body", [0.0, 0.0]);
        });
        let s1 = doc.project.clone();
        doc.project.add("ground", [0.0, 100.0]); // a drag in progress: no commit yet
        let s2 = doc.project.clone();
        doc.undo();
        assert_same(&doc.project, &s1, "undo of the pending edit");
        doc.redo();
        assert_same(&doc.project, &s2, "redo of the pending edit");
    }

    #[test]
    fn the_history_keeps_the_last_300_states() {
        let mut doc = Doc::new(Project::default(), None);
        let a = doc.project.add("body", [0.0, 0.0]);
        doc.commit();
        let mut states = vec![doc.project.clone()];
        for k in 1..=310 {
            edit(&mut doc, |d| d.project.comp_mut(a).unwrap().pos = [k as f32, 0.0]);
            states.push(doc.project.clone());
        }
        // 311 states exist; the history holds the 300 before the current one
        assert_eq!(doc.undo.len(), 300);
        for _ in 0..300 {
            doc.undo();
        }
        assert!(!doc.can_undo(), "no undo left after 300 steps");
        assert_same(&doc.project, &states[10], "the oldest state still reachable");
        doc.undo();
        assert_same(&doc.project, &states[10], "undo past the cap changes nothing");
        assert_eq!(doc.redo.len(), 300);
        for _ in 0..300 {
            doc.redo();
        }
        assert_same(&doc.project, states.last().unwrap(), "redo of all steps");
    }

    #[test]
    fn adding_a_component_and_connecting_two_interfaces_can_be_undone() {
        let (mut doc, a, b, g) = small_model();
        let s0 = doc.project.clone();
        edit(&mut doc, |d| {
            d.project.add("body", [400.0, 0.0]);
        });
        let c = doc.project.components.last().unwrap().id;
        assert_eq!(doc.project.components.len(), 4);
        assert_eq!(doc.project.comp(c).unwrap().name, "RigidBody-3");
        assert_eq!(doc.project.comp(c).unwrap().pos, [400.0, 0.0]);
        let s1 = doc.project.clone();

        edit(&mut doc, |d| {
            assert!(d.project.connect((b, "frame"), (c, "frame")));
        });
        assert_eq!(doc.project.connections.len(), 3);
        let s2 = doc.project.clone();
        // the same pair again, in either order, is ignored
        assert!(!doc.project.connect((c, "frame"), (b, "frame")));
        assert!(!doc.project.connect((b, "frame"), (c, "frame")));
        assert_eq!(doc.project.connections.len(), 3);
        assert_same(&doc.project, &s2, "a refused connection");
        let _ = (a, g);

        doc.undo();
        assert_same(&doc.project, &s1, "undo of the connection");
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the new component");
    }

    #[test]
    fn deleting_a_component_removes_its_connections_and_undo_brings_them_back() {
        let (mut doc, a, b, g) = small_model();
        doc.commit();
        let s0 = doc.project.clone();
        doc.canvas.selected = Some(Selection::Comp(a));
        edit(&mut doc, |d| assert!(d.canvas.delete_selected(&mut d.project)));
        assert_eq!(doc.project.components.len(), 2);
        assert!(doc.project.comp(a).is_none());
        assert!(doc.project.connections.is_empty(), "both connections of A went with it");
        assert!(doc.project.comp(b).is_some() && doc.project.comp(g).is_some());
        assert!(doc.canvas.selected.is_none());
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the delete");
        assert_eq!(doc.project.connections.len(), 2);
    }

    #[test]
    fn deleting_a_multi_selection_or_one_connection() {
        let (mut doc, a, b, g) = small_model();
        doc.commit();
        let s0 = doc.project.clone();

        doc.canvas.multi = vec![b, g];
        edit(&mut doc, |d| assert!(d.canvas.delete_selected(&mut d.project)));
        assert_eq!(doc.project.components.iter().map(|c| c.id).collect::<Vec<_>>(), [a]);
        assert!(doc.project.connections.is_empty());
        assert!(doc.canvas.multi.is_empty());
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the multi delete");

        doc.canvas.selected = Some(Selection::Conn(0));
        edit(&mut doc, |d| assert!(d.canvas.delete_selected(&mut d.project)));
        assert_eq!(doc.project.components.len(), 3, "deleting a connection keeps the components");
        assert_eq!(doc.project.connections.len(), 1);
        assert_eq!(doc.project.connections[0].a.comp, s0.connections[1].a.comp);
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the connection delete");

        // nothing selected, or a connection that does not exist: nothing to delete
        doc.canvas.selected = Some(Selection::Conn(9));
        assert!(!doc.canvas.delete_selected(&mut doc.project));
        assert!(!doc.canvas.delete_selected(&mut doc.project));
        assert_same(&doc.project, &s0, "delete without a selection");
    }

    #[test]
    fn duplicating_one_component_offsets_it_and_gives_it_a_new_name() {
        let (mut doc, a, _b, _g) = small_model();
        doc.project.comp_mut(a).unwrap().params.insert("mass".into(), Value::Num(7.5));
        doc.commit();
        let s0 = doc.project.clone();
        doc.canvas.selected = Some(Selection::Comp(a));
        edit(&mut doc, |d| assert!(d.canvas.duplicate_selected(&mut d.project)));
        assert_eq!(doc.project.components.len(), 4);
        let copy = doc.project.components.last().unwrap().clone();
        let src = doc.project.comp(a).unwrap().clone();
        assert_ne!(copy.id, a);
        assert_eq!(copy.kind, src.kind);
        assert_eq!(copy.pos, [src.pos[0] + 30.0, src.pos[1] + 30.0]);
        assert_eq!(copy.name, "RigidBody-3");
        assert_eq!(copy.params.get("mass"), Some(&Value::Num(7.5)), "attributes are copied");
        assert_eq!(doc.canvas.selected, Some(Selection::Comp(copy.id)), "the copy is selected");
        let mut names: Vec<&str> = doc.project.components.iter().map(|c| c.name.as_str()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), 4, "names are unique");
        // a duplicate does not take over connections
        assert_eq!(doc.project.connections.len(), 2);
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the duplicate");
    }

    #[test]
    fn duplicating_a_selection_makes_one_copy_of_each_with_unique_names() {
        let (mut doc, a, b, g) = small_model();
        doc.commit();
        let s0 = doc.project.clone();
        doc.canvas.multi = vec![a, b];
        edit(&mut doc, |d| assert!(d.canvas.duplicate_selected(&mut d.project)));
        assert_eq!(doc.project.components.len(), 5);
        let new: Vec<_> = doc.project.components[3..].iter().map(|c| (c.name.clone(), c.pos)).collect();
        assert_eq!(new, [("RigidBody-3".to_string(), [30.0, 30.0]), ("RigidBody-4".to_string(), [230.0, 30.0])]);
        assert_eq!(doc.canvas.multi.len(), 2);
        assert!(doc.canvas.multi.iter().all(|id| *id != a && *id != b));
        let copy_a = doc.canvas.multi[0];
        let copy_b = doc.canvas.multi[1];
        // the internal connection between the two duplicated components is recreated, while the
        // external connection (a -> g) is not copied
        assert_eq!(doc.project.connections.len(), 3);
        let copied_conn = &doc.project.connections[2];
        assert_eq!((copied_conn.a.comp, copied_conn.a.interface.as_str()), (copy_a, "frame"));
        assert_eq!((copied_conn.b.comp, copied_conn.b.interface.as_str()), (copy_b, "frame"));
        assert!(
            !doc.project.connections.iter().any(|c| {
                (c.a.comp == g && (c.b.comp == copy_a || c.b.comp == copy_b))
                    || (c.b.comp == g && (c.a.comp == copy_a || c.a.comp == copy_b))
            }),
            "external connection to unselected ground must not be copied"
        );
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the duplicate of two");
        // an empty selection duplicates nothing
        doc.canvas.multi.clear();
        doc.canvas.selected = None;
        assert!(!doc.canvas.duplicate_selected(&mut doc.project));
        assert_same(&doc.project, &s0, "duplicate without a selection");
    }

    #[test]
    fn duplicating_preserves_internal_connections_with_routing_and_skips_external() {
        let (mut doc, a, b, g) = small_model();
        let c = doc.project.add("body", [400.0, 0.0]);
        assert!(doc.project.connect((b, "frame"), (c, "frame")));
        doc.project.connections[0].pts = vec![[100.0, -40.0]];
        doc.project.connections[0].auto_sides = true;
        doc.commit();
        let s0 = doc.project.clone();
        let undo_before = doc.undo.len();

        doc.canvas.multi = vec![a, b];
        assert!(doc.duplicate_selected());
        assert_eq!(doc.undo.len(), undo_before + 1, "duplicate commits an undo snapshot");
        assert_eq!(doc.project.components.len(), 6);
        assert_eq!(doc.project.connections.len(), 4);
        let copy_a = doc.canvas.multi[0];
        let copy_b = doc.canvas.multi[1];
        let new_conn = doc.project.connections.last().unwrap();
        assert_eq!((new_conn.a.comp, new_conn.a.interface.as_str()), (copy_a, "frame"));
        assert_eq!((new_conn.b.comp, new_conn.b.interface.as_str()), (copy_b, "frame"));
        assert_eq!(new_conn.pts, vec![[130.0, -10.0]], "control points are shifted with the copies");
        assert!(new_conn.auto_sides, "routing flags are preserved");
        assert!(
            !doc.project.connections.iter().any(|conn| {
                let touches_copy =
                    conn.a.comp == copy_a || conn.a.comp == copy_b || conn.b.comp == copy_a || conn.b.comp == copy_b;
                let touches_ext = conn.a.comp == g || conn.b.comp == g || conn.a.comp == c || conn.b.comp == c;
                touches_copy && touches_ext
            }),
            "external connections to g and c must not be copied"
        );
        doc.undo();
        assert_same(&doc.project, &s0, "undo of duplicate with internal connections");
    }

    #[test]
    fn copy_and_paste_offsets_names_selects_commits_undo_and_preserves_internal_connections() {
        let (mut doc, a, b, g) = small_model();
        doc.commit();
        let s0 = doc.project.clone();
        assert!(doc.copy_selected().is_none(), "nothing selected copies nothing");

        doc.canvas.multi = vec![a, b];
        let mut clip = doc.copy_selected().expect("multi-selection copies");
        assert_eq!(clip.components.len(), 2);
        assert_eq!(clip.connections.len(), 1, "only internal connection a-b is captured, not a-g");

        // First paste: (+30, +30), unique names, newly pasted selected, undo snapshot committed
        assert!(doc.paste_clipboard(&mut clip, None));
        assert_eq!(doc.undo.len(), 1);
        assert_eq!(doc.project.components.len(), 5);
        assert!(doc.canvas.selected.is_none());
        assert_eq!(doc.canvas.multi.len(), 2);
        let (p1a, p1b) = (doc.canvas.multi[0], doc.canvas.multi[1]);
        assert_eq!(doc.project.comp(p1a).unwrap().name, "RigidBody-3");
        assert_eq!(doc.project.comp(p1b).unwrap().name, "RigidBody-4");
        assert_eq!(doc.project.comp(p1a).unwrap().pos, [30.0, 30.0]);
        assert_eq!(doc.project.comp(p1b).unwrap().pos, [230.0, 30.0]);
        assert_eq!(doc.project.connections.len(), 3);
        let c1 = &doc.project.connections[2];
        assert_eq!((c1.a.comp, c1.a.interface.as_str()), (p1a, "frame"));
        assert_eq!((c1.b.comp, c1.b.interface.as_str()), (p1b, "frame"));
        assert!(!doc.project.connections.iter().any(|c| {
            (c.a.comp == g || c.b.comp == g)
                && (c.a.comp == p1a || c.b.comp == p1a || c.a.comp == p1b || c.b.comp == p1b)
        }));
        let s1 = doc.project.clone();

        // Second paste cascades by another (+30, +30) -> (+60, +60) total offset
        assert!(doc.paste_clipboard(&mut clip, None));
        assert_eq!(doc.undo.len(), 2);
        assert_eq!(doc.project.components.len(), 7);
        let (p2a, p2b) = (doc.canvas.multi[0], doc.canvas.multi[1]);
        assert_eq!(doc.project.comp(p2a).unwrap().name, "RigidBody-5");
        assert_eq!(doc.project.comp(p2b).unwrap().name, "RigidBody-6");
        assert_eq!(doc.project.comp(p2a).unwrap().pos, [60.0, 60.0]);
        assert_eq!(doc.project.comp(p2b).unwrap().pos, [260.0, 60.0]);
        assert_eq!(doc.project.connections.len(), 4);
        let c2 = &doc.project.connections[3];
        assert_eq!((c2.a.comp, c2.a.interface.as_str()), (p2a, "frame"));
        assert_eq!((c2.b.comp, c2.b.interface.as_str()), (p2b, "frame"));
        let s2 = doc.project.clone();

        // Explicit canvas target centers the pasted group around (500, 400)
        assert!(doc.paste_clipboard(&mut clip, Some([500.0, 400.0])));
        assert_eq!(doc.undo.len(), 3);
        let (p3a, p3b) = (doc.canvas.multi[0], doc.canvas.multi[1]);
        assert_eq!(doc.project.comp(p3a).unwrap().pos, [400.0, 400.0]);
        assert_eq!(doc.project.comp(p3b).unwrap().pos, [600.0, 400.0]);
        assert_eq!(doc.project.connections.len(), 5);

        // Undo restores each prior state bit-for-bit
        doc.undo();
        assert_same(&doc.project, &s2, "undo 3rd paste");
        doc.undo();
        assert_same(&doc.project, &s1, "undo 2nd paste");
        doc.undo();
        assert_same(&doc.project, &s0, "undo 1st paste");

        // Pasting an empty clipboard is a no-op
        let mut empty_clip = super::super::canvas::ComponentClipboard {
            components: Vec::new(),
            connections: Vec::new(),
            geometries: Default::default(),
            subs: Vec::new(),
            paste_count: 0,
        };
        assert!(!doc.paste_clipboard(&mut empty_clip, None));
        assert_same(&doc.project, &s0, "empty paste changes nothing");
    }

    #[test]
    fn copy_and_paste_preserves_geometry_after_delete_and_works_across_documents() {
        // Single custom-named component with bound geometry: copy, delete original, then paste twice
        let mut p = Project::default();
        let f = p.add("fe_line", [10.0, 20.0]);
        p.rename(f, "Beam");
        let mut doc = Doc::new(p, None);
        assert_eq!(doc.project.geometries.len(), 1);
        doc.canvas.selected = Some(Selection::Comp(f));
        let mut clip = doc.copy_selected().expect("single component copies");

        edit(&mut doc, |d| assert!(d.canvas.delete_selected(&mut d.project)));
        assert!(doc.project.components.is_empty());
        assert!(doc.project.geometries.is_empty());

        assert!(doc.paste_clipboard(&mut clip, None));
        assert_eq!(doc.project.components.len(), 1);
        assert_eq!(doc.project.geometries.len(), 1, "geometry asset restored from clipboard snapshot");
        let first_id = doc.project.components[0].id;
        assert_eq!(doc.project.components[0].name, "Beam");
        assert_eq!(doc.canvas.selected, Some(Selection::Comp(first_id)));

        assert!(doc.paste_clipboard(&mut clip, None));
        assert_eq!(doc.project.components.len(), 2);
        assert_eq!(doc.project.geometries.len(), 2, "second paste gets an independent geometry copy");
        assert_eq!(doc.project.components[1].name, "Beam-2");
        assert_ne!(
            doc.project.components[0].geom.as_ref().unwrap().asset_id,
            doc.project.components[1].geom.as_ref().unwrap().asset_id
        );

        // Cross-document paste preserves names (when free) and internal connections
        let (mut src_doc, a, b, _g) = small_model();
        src_doc.canvas.multi = vec![a, b];
        let mut cross_clip = src_doc.copy_selected().expect("source copies");
        let mut dst_doc = Doc::new(Project::default(), None);
        assert!(dst_doc.paste_clipboard(&mut cross_clip, None));
        assert_eq!(dst_doc.undo.len(), 1);
        assert_eq!(dst_doc.project.components.len(), 2);
        assert_eq!(dst_doc.project.components[0].name, "RigidBody-1");
        assert_eq!(dst_doc.project.components[1].name, "RigidBody-2");
        assert_eq!(dst_doc.project.connections.len(), 1);
        let conn = &dst_doc.project.connections[0];
        assert_eq!(conn.a.comp, dst_doc.project.components[0].id);
        assert_eq!(conn.b.comp, dst_doc.project.components[1].id);
    }

    #[test]
    fn duplicating_a_component_with_geometry_copies_the_asset() {
        let mut p = Project::default();
        let f = p.add("fe_line", [0.0, 0.0]);
        let asset =
            p.comp(f).and_then(|c| c.geom.as_ref()).map(|g| g.asset_id).expect("fe_line is bound to a default asset");
        let mut doc = Doc::new(p, None);
        let s0 = doc.project.clone();
        let n_assets = s0.geometries.len();
        doc.canvas.selected = Some(Selection::Comp(f));
        edit(&mut doc, |d| assert!(d.canvas.duplicate_selected(&mut d.project)));
        let copy = doc.project.components.last().unwrap();
        let copy_asset = copy.geom.as_ref().expect("the copy has a geometry").asset_id;
        assert_ne!(copy_asset, asset, "the copy edits its own asset");
        assert_eq!(doc.project.geometries.len(), n_assets + 1);
        let mut gnames: Vec<&str> = doc.project.geometries.iter().map(|g| g.name.as_str()).collect();
        gnames.sort();
        gnames.dedup();
        assert_eq!(gnames.len(), n_assets + 1, "asset names are unique");
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the duplicate with geometry");
        assert_eq!(doc.project.geometries.len(), n_assets);
    }

    #[test]
    fn deleting_a_component_with_geometry_removes_the_unused_asset() {
        let mut p = Project::default();
        let f = p.add("fe_line", [0.0, 0.0]);
        let mut doc = Doc::new(p, None);
        let s0 = doc.project.clone();
        assert!(!s0.geometries.is_empty());
        doc.canvas.selected = Some(Selection::Comp(f));
        edit(&mut doc, |d| assert!(d.canvas.delete_selected(&mut d.project)));
        assert!(doc.project.components.is_empty());
        assert!(doc.project.geometries.is_empty(), "the asset nothing refers to is dropped");
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the delete with geometry");
    }

    #[test]
    fn renaming_a_component_is_one_undo_step() {
        let (mut doc, a, b, _g) = small_model();
        doc.commit();
        let s0 = doc.project.clone();
        edit(&mut doc, |d| {
            d.project.rename(a, "Chassis");
        });
        assert_eq!(doc.project.comp(a).unwrap().name, "Chassis");
        assert_eq!(doc.project.comp(b).unwrap().name, "RigidBody-2", "the others keep their names");
        assert_eq!(doc.undo.len(), 1);
        // the connections refer to the component by id, so a rename keeps them
        assert_eq!(doc.project.connections.len(), 2);
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the rename");
        doc.redo();
        assert_eq!(doc.project.comp(a).unwrap().name, "Chassis");
    }

    #[test]
    fn renaming_enforces_unique_non_empty_component_names() {
        use super::super::props::RenameError;
        let (mut doc, a, b, _g) = small_model();
        doc.commit();
        let s0 = doc.project.clone();

        // Valid rename updates name and records one undo step
        assert_eq!(doc.rename_component(a, "Chassis"), Ok("Chassis".to_string()));
        assert_eq!(doc.project.comp(a).unwrap().name, "Chassis");
        assert_eq!(doc.undo.len(), 1);

        // Duplicate name (exact or padded with whitespace) is rejected with no state change or undo step
        assert_eq!(doc.rename_component(b, "Chassis"), Err(RenameError::Duplicate("Chassis".to_string())));
        assert_eq!(doc.rename_component(b, "  Chassis  "), Err(RenameError::Duplicate("Chassis".to_string())));
        assert_eq!(doc.project.comp(b).unwrap().name, "RigidBody-2");
        assert_eq!(doc.undo.len(), 1);

        // Blank / whitespace-only names are rejected
        assert_eq!(doc.rename_component(b, ""), Err(RenameError::Empty));
        assert_eq!(doc.rename_component(b, "   "), Err(RenameError::Empty));
        assert_eq!(doc.project.comp(b).unwrap().name, "RigidBody-2");
        assert_eq!(doc.undo.len(), 1);

        // Renaming a component to its own current name is accepted as a no-op
        assert_eq!(doc.rename_component(a, "  Chassis  "), Ok("Chassis".to_string()));
        assert_eq!(doc.undo.len(), 1);

        // Unknown component id reports NotFound
        assert_eq!(doc.rename_component(9999, "Ghost"), Err(RenameError::NotFound));

        // Trimmed unique name succeeds
        assert_eq!(doc.rename_component(b, "  Arm  "), Ok("Arm".to_string()));
        assert_eq!(doc.project.comp(b).unwrap().name, "Arm");
        assert_eq!(doc.undo.len(), 2);

        // Undoing frees "Chassis" again so another component can take it
        doc.undo();
        doc.undo();
        assert_same(&doc.project, &s0, "undo restores original names");
        assert_eq!(doc.rename_component(b, "Chassis"), Ok("Chassis".to_string()));
        assert_eq!(doc.project.comp(b).unwrap().name, "Chassis");
    }

    #[test]
    fn undo_drops_a_selection_that_no_longer_exists() {
        let (mut doc, a, _b, _g) = small_model();
        doc.commit();
        edit(&mut doc, |d| {
            d.project.add("body", [400.0, 0.0]);
        });
        let c = doc.project.components.last().unwrap().id;
        doc.canvas.selected = Some(Selection::Comp(c));
        doc.undo();
        assert!(doc.canvas.selected.is_none(), "the selected component was removed by the undo");
        doc.canvas.selected = Some(Selection::Comp(a));
        doc.redo();
        assert_eq!(doc.canvas.selected, Some(Selection::Comp(a)), "a selection that still exists is kept");
    }

    #[test]
    fn typed_numbers_in_scientific_notation() {
        use omp::model::parse_sci;
        let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} vs {b}");
        close(parse_sci("1e-6").unwrap(), 1e-6);
        close(parse_sci("2.5E-8").unwrap(), 2.5e-8);
        close(parse_sci(" 1.5e3 ").unwrap(), 1500.0);
        close(parse_sci("1x10^-6").unwrap(), 1e-6);
        close(parse_sci("2.5*10^7").unwrap(), 2.5e7);
        close(parse_sci("\u{2212}3.5e2").unwrap(), -350.0);
        assert_eq!(parse_sci("0.25"), Some(0.25));
        for bad in ["", "abc", "1e", "inf", "NaN", "1x10^"] {
            assert_eq!(parse_sci(bad), None, "{bad:?} is not a number");
        }
    }

    #[test]
    fn a_value_typed_in_a_display_unit_is_stored_in_the_si_unit() {
        use super::super::props::display_affine;
        let rel = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs().max(1e-30), "{a} vs {b}");
        // length stored in m, shown in mm: typing 5 gives 5 mm = 0.005 m
        let (a, b) = display_affine("m", "mm");
        rel(numfield::from_display(5.0, a, b), 0.005);
        rel(numfield::to_display(0.005, a, b), 5.0);
        // typed in scientific notation in the display unit
        rel(numfield::from_display(omp::model::parse_sci("2.5e-1").unwrap(), a, b), 2.5e-4);
        // no display unit chosen: the typed number is the stored one, exactly
        let (a, b) = display_affine("m", "");
        assert_eq!(numfield::from_display(0.1, a, b).to_bits(), 0.1f64.to_bits());
        // offset unit: 25 degC = 298.15 K
        let (a, b) = display_affine("K", "°C");
        rel(numfield::from_display(25.0, a, b), 298.15);
        rel(numfield::to_display(273.15, a, b), 0.0);
        // a display unit of another family does not convert
        assert_eq!(display_affine("m", "s"), (1.0, 0.0));
    }

    #[test]
    fn an_expression_with_units_ends_in_the_attribute_unit() {
        let p = Project::default();
        let ev = |t: &str, unit: &str| p.cases.eval_attr(t, 0, unit).unwrap();
        let rel = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} vs {b}");
        rel(ev("5[mm]", "m"), 0.005);
        rel(ev("2.5e-3[m]", "m"), 2.5e-3);
        rel(ev("1.5[in]", "m"), 0.0381);
        rel(ev("2*5[mm] + 1[cm]", "m"), 0.02);
    }

    #[test]
    fn a_case_parameter_reference_survives_other_edits_and_undo() {
        let mut p = Project::default();
        p.cases.add_param("L", 0.2);
        let a = p.add("body", [0.0, 0.0]);
        p.set(a, "radius", Value::Param("L".into()));
        assert_eq!(p.referenced_params(), ["L"]);
        let mut doc = Doc::new(p, None);
        let s0 = doc.project.clone();

        // another attribute of the same component is typed
        edit(&mut doc, |d| d.project.set(a, "mass", Value::Num(2.5e1)));
        let c = doc.project.comp(a).unwrap();
        assert_eq!(c.params.get("radius"), Some(&Value::Param("L".into())), "the reference is kept");
        assert_eq!(c.params.get("mass"), Some(&Value::Num(25.0)));
        // the reference still follows the case value
        doc.project.cases.params[0].values[0] = 0.3;
        assert_eq!(doc.project.cases.eval_attr("L", 0, "m"), Ok(0.3));
        doc.project.cases.params[0].values[0] = 0.2;
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the attribute edit");

        // "Switch to fixed number" writes the value of the reference; undo brings the reference back
        let fixed = doc.project.cases.eval_attr("L", 0, "m").unwrap();
        edit(&mut doc, |d| d.project.set(a, "radius", Value::Num(fixed)));
        assert_eq!(doc.project.comp(a).unwrap().params.get("radius"), Some(&Value::Num(0.2)));
        assert!(doc.project.referenced_params().is_empty());
        doc.undo();
        assert_same(&doc.project, &s0, "undo of the switch to a fixed number");
        assert_eq!(doc.project.referenced_params(), ["L"]);
    }

    /// Memory held by one undo step: every step is a complete clone of the project, so a step costs
    /// about as much as the model. The serialized size is a lower bound for the heap size of a
    /// project; the numbers are printed (run with `--nocapture`) for sizing a bound on the history.
    #[test]
    fn undo_step_size_of_models_with_geometry() {
        let mut sizes: Vec<(String, usize, usize, usize)> = vec![];
        for d in omp::demos::demos().into_iter().filter(|d| d.dim.contains("3D")).take(40) {
            let p = (d.build)();
            if p.geometries.is_empty() {
                continue;
            }
            let bytes = serde_json::to_vec(&p).expect("serializes").len();
            sizes.push((d.id.to_string(), p.components.len(), p.geometries.len(), bytes));
        }
        assert!(!sizes.is_empty(), "no example with geometry among the first 3D examples");
        sizes.sort_by_key(|s| s.3);
        let (id, nc, ng, bytes) = sizes.last().unwrap().clone();
        let median = sizes[sizes.len() / 2].3;
        eprintln!(
            "undo step size (serialized project, {} models with geometry): median {median} B, largest {id} ({nc} components, {ng} assets) {bytes} B",
            sizes.len()
        );
        eprintln!(
            "history of 300 steps of the largest: about {:.1} MB (serialized size; heap is larger)",
            300.0 * bytes as f64 / 1e6
        );
        // the history grows with the model: a step of a model with geometry is not smaller than one
        // of an empty model, and each step is an independent clone
        let empty = serde_json::to_vec(&Project::default()).unwrap().len();
        assert!(bytes > empty);
        let mut doc = Doc::new(Project::default(), None);
        for k in 0..3 {
            edit(&mut doc, |d| {
                d.project.add("fe_line", [k as f32 * 100.0, 0.0]);
            });
        }
        assert_eq!(doc.undo.len(), 3);
        assert!(doc.undo.windows(2).all(|w| w[0].components.len() + 1 == w[1].components.len()));
    }

    #[test]
    fn undo_history_deduplicates_embedded_geometry_text_with_arc_str() {
        let mut p = Project::default();
        let big_payload = "A".repeat(64 * 1024);
        let mut g = omp::geom::GeometryAsset::default();
        g.id = 1;
        g.name = "ImportedPart".into();
        g.features.push(omp::geom::GeomFeature {
            id: 1,
            name: "step".into(),
            enabled: true,
            op: omp::geom::BoolOpOrMod::default(),
            region: None,
            shape: omp::geom::GeomOp::SurfaceImport {
                src: omp::geom::ImportSource {
                    path: "part.step".into(),
                    embedded_b64: Some(big_payload.clone()),
                    ..Default::default()
                },
            },
        });
        p.geometries.push(g);
        let mut asm = omp_cad::AssemblyAsset::new("CadAsm");
        asm.solidcraft_json = Some(big_payload.clone());
        p.assemblies.push(asm);

        let mut doc = Doc::new(p, None);
        for k in 0..10 {
            doc.project.add("fe_line", [k as f32 * 50.0, 0.0]);
            doc.commit();
        }
        assert_eq!(doc.undo.len(), 10);
        // All 10 snapshots must share the exact same Arc<str> allocation for both embedded blobs.
        let first_geom_arc = &doc.undo[0].blobs[0].1;
        let first_cad_arc = &doc.undo[0].blobs[1].1;
        for snap in &doc.undo {
            assert_eq!(snap.blobs.len(), 2);
            assert!(Arc::ptr_eq(&snap.blobs[0].1, first_geom_arc));
            assert!(Arc::ptr_eq(&snap.blobs[1].1, first_cad_arc));
        }
        // Undoing and redoing must restore the exact embedded text intact.
        for _ in 0..10 {
            doc.undo();
        }
        let restored = match &doc.project.geometries[0].features[0].shape {
            omp::geom::GeomOp::SurfaceImport { src } => src.embedded_b64.as_deref(),
            _ => None,
        };
        assert_eq!(restored, Some(big_payload.as_str()));
        assert_eq!(doc.project.assemblies[0].solidcraft_json.as_deref(), Some(big_payload.as_str()));
    }
}
