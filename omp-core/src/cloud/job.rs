//! Job execution shared by `omp-worker` and `omp-server`: resolving a model from a request, running its
//! cases through the same path as `omp-cli run` ([`crate::run::run_cases`]) or evaluating one parameter
//! override exactly like the optimisation / DOE / Monte Carlo studies do, and a bounded job queue with
//! status, log, progress and cancellation.

use crate::model::Project;
use crate::run::{self, CaseResult, EvalMode, RunMsg};
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// What to run: the body of `POST /v1/jobs` (and of a portal run, which has no model fields).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct JobRequest {
    /// Hash of a model uploaded with `PUT /v1/models/{sha256}`.
    #[serde(default)]
    pub model_id: Option<String>,
    /// The model itself (JSON of `Project`, or of a saved model with results).
    #[serde(default)]
    pub model: Option<Json>,
    /// A built-in example (id or index).
    #[serde(default)]
    pub example: Option<String>,
    /// Case indices to run (default: the active cases).
    #[serde(default)]
    pub cases: Option<Vec<usize>>,
    /// With `overrides`: the case the overrides are applied to (default 0).
    #[serde(default)]
    pub base_case: Option<usize>,
    /// Case-parameter overrides; the job then evaluates a single case (reported as case 0), like one evaluation of a study.
    #[serde(default)]
    pub overrides: Option<Vec<(String, f64)>>,
    /// `"full"` (default) or `"kpi"` (no animation frames and fields); only for override jobs.
    #[serde(default)]
    pub mode: Option<String>,
    /// `"summary"`, `"results"` (default), `"full"` (results with animation frames), `"hdf5"`.
    #[serde(default)]
    pub outputs: Option<Vec<String>>,
    #[serde(default)]
    pub label: Option<String>,
    /// Study time settings to apply to the model before running.
    #[serde(default)]
    pub study: Option<StudyOverride>,
}

/// Time settings that replace those of the model.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StudyOverride {
    #[serde(default)]
    pub t_end: Option<f64>,
    #[serde(default)]
    pub dt: Option<f64>,
    #[serde(default)]
    pub out_dt: Option<f64>,
}

/// How to run a resolved model.
#[derive(Clone)]
pub struct ExecSpec {
    pub cases: Vec<usize>,
    pub overrides: Option<Vec<(String, f64)>>,
    pub base_case: usize,
    pub mode: EvalMode,
    /// Run the cases on this pool of workers (falls back to running here when no worker can be used).
    pub remote: Option<Arc<super::client::RemotePool>>,
}

impl ExecSpec {
    /// The default: the active cases of `p`, no overrides.
    pub fn active(p: &Project) -> ExecSpec {
        ExecSpec {
            cases: (0..p.cases.cases.len()).filter(|i| p.cases.cases[*i].active).collect(),
            overrides: None,
            base_case: 0,
            mode: EvalMode::Full,
            remote: None,
        }
    }
}

/// Parses model bytes: plain model JSON, a saved model with results (`omp-model-with-results-1`), a gzip of either,
/// or an HDF5 `.ompr`. Applies the format migrations like opening a file does.
pub fn load_model_bytes(bytes: &[u8]) -> Result<Project, String> {
    use std::io::Read;
    if crate::hdf5::is_hdf5_bytes(bytes) {
        let tmp = std::env::temp_dir().join(format!("omp-cloud-upload-{}-{}.ompr", std::process::id(), nanos()));
        std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
        let r = run::load_file_full(&tmp);
        let _ = std::fs::remove_file(&tmp);
        let (mut p, _, _, _) = r?;
        crate::migrate::migrate(&mut p);
        return Ok(p);
    }
    let owned;
    let bytes = if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut out = vec![];
        flate2::read::GzDecoder::new(bytes)
            .read_to_end(&mut out)
            .map_err(|e| format!("corrupt compressed model: {e}"))?;
        owned = out;
        &owned[..]
    } else {
        bytes
    };
    let v: Json = serde_json::from_slice(bytes).map_err(|e| format!("not model JSON: {e}"))?;
    load_model_value(v)
}

/// Like [`load_model_bytes`] for an already parsed JSON value.
pub fn load_model_value(v: Json) -> Result<Project, String> {
    let mut p: Project = if v.get("project").is_some() && v.get("format").is_some() {
        let m: run::SavedModel = serde_json::from_value(v).map_err(|e| format!("saved model: {e}"))?;
        m.project
    } else {
        serde_json::from_value(v).map_err(|e| format!("model: {e}"))?
    };
    crate::subassembly::sync_instances(&mut p);
    crate::migrate::migrate(&mut p);
    Ok(p)
}

/// A built-in example by id or index.
pub fn example_project(id: &str) -> Result<Project, String> {
    crate::demo_registry::build_demo(id)
}

/// Loads what the command line names, like `omp-cli`: a model or results file (stored results are returned
/// with it), an example number or an example id.
pub fn load_arg(arg: &str) -> Result<(Project, Vec<CaseResult>), String> {
    if std::path::Path::new(arg).is_file() {
        let (mut p, results, _, _) = run::load_file_full(std::path::Path::new(arg))?;
        crate::migrate::migrate(&mut p);
        return Ok((p, results));
    }
    match example_project(arg) {
        Ok(p) => Ok((p, vec![])),
        Err(e) => Err(format!("cannot load '{arg}': not a file, and {e}")),
    }
}

pub fn nanos() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
}

pub fn unix_secs() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Runs `spec` on `project`; progress (`case`, fraction) and log lines (`case`, text) are reported while the cases run.
/// With overrides the model is evaluated like one study evaluation (`CaseSetup::with_overrides`, reported as case 0);
/// otherwise the cases run at the same time where the cores allow ([`crate::run::run_cases`]). Results come back in case order.
pub fn execute(
    project: &Project,
    spec: &ExecSpec,
    cancel: &AtomicBool,
    progress: &(dyn Fn(usize, f32) + Sync),
    log: &(dyn Fn(usize, &str) + Sync),
) -> Vec<CaseResult> {
    if let Some(pool) = &spec.remote {
        let first = spec.cases.first().copied().unwrap_or(0);
        let remote = match &spec.overrides {
            Some(ov) => pool.eval(project, spec.base_case, ov, spec.mode, cancel).map(|r| vec![r]),
            None => pool.run_cases(project, &spec.cases, cancel),
        };
        match remote {
            Ok(rs) => {
                for r in &rs {
                    progress(r.case, 1.0);
                    for l in &r.log {
                        log(r.case, l);
                    }
                }
                return rs;
            }
            Err(e) => log(first, &format!("remote workers not used ({e}); running here")),
        }
    }
    if let Some(ov) = &spec.overrides {
        let mut p = project.clone();
        p.cases = p.cases.with_overrides(spec.base_case, ov);
        p.opt = None;
        p.mc = None;
        let mode = spec.mode;
        let r = std::thread::scope(|s| {
            std::thread::Builder::new()
                .name("omp-eval".into())
                .stack_size(64 << 20)
                .spawn_scoped(s, || {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut prog = |f: f32| progress(0, f);
                        let mut lg = |l: &str| log(0, l);
                        run::run_case_with_mode(&p, 0, mode, cancel, &mut prog, &mut lg, None)
                    }))
                    .unwrap_or_else(|e| {
                        let what = e
                            .downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| e.downcast_ref::<String>().cloned())
                            .unwrap_or_default();
                        let mut r = run::empty_result(&p, 0);
                        r.error = Some(format!("the run stopped on an internal error: {what}"));
                        r
                    })
                })
                .map(|h| h.join())
        });
        return match r {
            Ok(Ok(r)) => vec![r],
            _ => {
                let mut r = run::empty_result(project, 0);
                r.error = Some("the evaluation thread failed".into());
                vec![r]
            }
        };
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let mut all = vec![];
    std::thread::scope(|s| {
        let cases = &spec.cases;
        s.spawn(move || run::run_cases(project, cases, cancel, &tx, false));
        // the loop ends when the runner has returned and dropped its sender
        for m in rx {
            match m {
                RunMsg::Log { case, line } => log(case, &line),
                RunMsg::Progress { case, frac } => progress(case, frac),
                RunMsg::Done(r) => all.push(*r),
                _ => {}
            }
        }
    });
    all.sort_by_key(|r| r.case);
    all
}

// ------------------------------------------------------------------------------------------------ models

/// Models uploaded by hash (bounded; the oldest are dropped).
pub struct ModelStore {
    inner: Mutex<(HashMap<String, Arc<Project>>, VecDeque<String>)>,
    cap: usize,
}

impl ModelStore {
    pub fn new(cap: usize) -> ModelStore {
        ModelStore { inner: Mutex::new((HashMap::new(), VecDeque::new())), cap: cap.max(1) }
    }

    pub fn contains(&self, id: &str) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).0.contains_key(id)
    }

    pub fn get(&self, id: &str) -> Option<Arc<Project>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).0.get(id).cloned()
    }

    pub fn put(&self, id: &str, p: Project) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.0.insert(id.to_string(), Arc::new(p)).is_none() {
            g.1.push_back(id.to_string());
        }
        while g.1.len() > self.cap {
            if let Some(old) = g.1.pop_front() {
                g.0.remove(&old);
            }
        }
    }
}

/// The model a request names, with the study overrides applied.
pub fn resolve_model(req: &JobRequest, store: &ModelStore) -> Result<Arc<Project>, String> {
    let base: Arc<Project> = if let Some(id) = &req.model_id {
        store.get(id).ok_or_else(|| format!("unknown model_id {id}: upload it first (PUT /v1/models/<sha256>)"))?
    } else if let Some(m) = &req.model {
        Arc::new(load_model_value(m.clone())?)
    } else if let Some(e) = &req.example {
        Arc::new(example_project(e)?)
    } else {
        return Err("the job names no model: give model_id, model or example".into());
    };
    match &req.study {
        Some(s) if s.t_end.is_some() || s.dt.is_some() || s.out_dt.is_some() => {
            let mut p = (*base).clone();
            if let Some(v) = s.t_end {
                p.study.t_end = v;
            }
            if let Some(v) = s.dt {
                p.study.dt = v;
            }
            if let Some(v) = s.out_dt {
                p.study.out_dt = v;
            }
            Ok(Arc::new(p))
        }
        _ => Ok(base),
    }
}

// ------------------------------------------------------------------------------------------------ queue

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn name(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Done => "done",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
        }
    }

    pub fn finished(self) -> bool {
        matches!(self, JobState::Done | JobState::Failed | JobState::Cancelled)
    }
}

struct JobInner {
    state: JobState,
    /// per case: fraction done (in the order of `ExecSpec::cases`, or one entry for an override job)
    progress: Vec<(usize, f32)>,
    log: Vec<String>,
    results: Vec<CaseResult>,
    error: Option<String>,
    started: Option<Instant>,
    finished: Option<Instant>,
}

/// One queued or running job.
pub struct Job {
    pub id: String,
    pub label: String,
    pub project: Arc<Project>,
    pub spec: ExecSpec,
    pub outputs: Vec<String>,
    pub cancel: Arc<AtomicBool>,
    pub submitted: Instant,
    pub submitted_unix: f64,
    inner: Mutex<JobInner>,
    cv: Condvar,
}

/// Most log lines kept per job.
const MAX_LOG: usize = 5000;

impl Job {
    fn new(id: String, label: String, project: Arc<Project>, spec: ExecSpec, outputs: Vec<String>) -> Job {
        Job {
            id,
            label,
            project,
            spec,
            outputs,
            cancel: Arc::new(AtomicBool::new(false)),
            submitted: Instant::now(),
            submitted_unix: unix_secs(),
            inner: Mutex::new(JobInner {
                state: JobState::Queued,
                progress: vec![],
                log: vec![],
                results: vec![],
                error: None,
                started: None,
                finished: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, JobInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn state(&self) -> JobState {
        self.lock().state
    }

    /// Blocks until the job has finished or `timeout` has passed.
    pub fn wait(&self, timeout: Duration) -> JobState {
        let end = Instant::now() + timeout;
        let mut g = self.lock();
        while !g.state.finished() {
            let now = Instant::now();
            if now >= end {
                break;
            }
            g = self.cv.wait_timeout(g, end - now).unwrap_or_else(|e| e.into_inner()).0;
        }
        g.state
    }

    /// Blocks until the state differs from `from` or `timeout` has passed.
    pub fn wait_change(&self, from: JobState, timeout: Duration) -> JobState {
        let end = Instant::now() + timeout;
        let mut g = self.lock();
        while g.state == from {
            let now = Instant::now();
            if now >= end {
                break;
            }
            g = self.cv.wait_timeout(g, end - now).unwrap_or_else(|e| e.into_inner()).0;
        }
        g.state
    }

    pub fn results(&self) -> Vec<CaseResult> {
        self.lock().results.clone()
    }

    /// Reads the results without copying them.
    pub fn with_results<T>(&self, f: impl FnOnce(&[CaseResult]) -> T) -> T {
        f(&self.lock().results)
    }

    pub fn log_from(&self, from: usize) -> (Vec<String>, usize) {
        let g = self.lock();
        let from = from.min(g.log.len());
        (g.log[from..].to_vec(), g.log.len())
    }

    /// Status JSON of a job: id, label, state, overall progress, per-case state / progress / wall time / error and the log tail.
    pub fn status_json(&self) -> Json {
        let g = self.lock();
        let overall = if g.state.finished() {
            1.0
        } else if g.progress.is_empty() {
            0.0
        } else {
            g.progress.iter().map(|(_, f)| *f as f64).sum::<f64>()
                / self.spec.cases.len().max(g.progress.len()).max(1) as f64
        };
        let cases: Vec<Json> = if self.spec.overrides.is_some() {
            vec![
                json!({"index": 0, "state": g.state.name(), "progress": g.progress.first().map(|p| p.1).unwrap_or(0.0)}),
            ]
        } else {
            self.spec
                .cases
                .iter()
                .map(|&c| {
                    let f = g.progress.iter().find(|p| p.0 == c).map(|p| p.1).unwrap_or(0.0);
                    let done = g.results.iter().find(|r| r.case == c);
                    json!({
                        "index": c,
                        "name": self.project.cases.cases.get(c).map(|x| x.name.as_str()).unwrap_or("?"),
                        "state": match done { Some(r) if r.error.is_some() => "failed", Some(_) => "done", None if g.state == JobState::Running => "running", None => g.state.name() },
                        "progress": if done.is_some() { 1.0 } else { f as f64 },
                        "wall_s": done.map(|r| r.wall_time),
                        "error": done.and_then(|r| r.error.clone()),
                    })
                })
                .collect()
        };
        let tail: Vec<&String> = g.log.iter().rev().take(20).collect::<Vec<_>>().into_iter().rev().collect();
        json!({
            "id": self.id,
            "label": self.label,
            "state": g.state.name(),
            "progress": overall,
            "cases": cases,
            "log_tail": tail,
            "error": g.error,
            "submitted_s": self.submitted_unix,
            "wall_s": match (g.started, g.finished) { (Some(a), Some(b)) => Some((b - a).as_secs_f64()), (Some(a), None) => Some(a.elapsed().as_secs_f64()), _ => None },
        })
    }
}

struct QueueInner {
    jobs: HashMap<String, Arc<Job>>,
    pending: VecDeque<Arc<Job>>,
    counter: u64,
    running: usize,
    shutdown: bool,
}

/// A bounded job queue served by `capacity` runner threads.
pub struct JobQueue {
    inner: Mutex<QueueInner>,
    cv: Condvar,
    pub capacity: usize,
    max_pending: usize,
    max_kept: usize,
    max_job_wall: Option<Duration>,
    started: Instant,
    prefix: String,
}

impl JobQueue {
    /// Starts `capacity` runner threads. `max_pending` bounds the waiting jobs (a submit beyond it fails with "busy").
    pub fn start(capacity: usize, max_pending: usize, id_prefix: &str) -> Arc<JobQueue> {
        Self::start_with_timeout(capacity, max_pending, id_prefix, None)
    }

    /// Starts `capacity` runner threads with an optional per-job wall-clock limit `max_job_wall`.
    pub fn start_with_timeout(
        capacity: usize,
        max_pending: usize,
        id_prefix: &str,
        max_job_wall: Option<Duration>,
    ) -> Arc<JobQueue> {
        let capacity = capacity.max(1);
        let q = Arc::new(JobQueue {
            inner: Mutex::new(QueueInner {
                jobs: HashMap::new(),
                pending: VecDeque::new(),
                counter: 0,
                running: 0,
                shutdown: false,
            }),
            cv: Condvar::new(),
            capacity,
            max_pending: max_pending.max(1),
            max_kept: 512,
            max_job_wall,
            started: Instant::now(),
            prefix: id_prefix.to_string(),
        });
        for k in 0..capacity {
            let q = q.clone();
            let _ = std::thread::Builder::new()
                .name(format!("omp-job-runner-{k}"))
                .stack_size(16 << 20)
                .spawn(move || q.runner());
        }
        q
    }

    pub fn uptime_s(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub fn counts(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.running, g.pending.len())
    }

    pub fn shutdown(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.shutdown = true;
        for j in g.jobs.values() {
            j.cancel.store(true, Ordering::Relaxed);
        }
        self.cv.notify_all();
    }

    /// Queues a job; `Err` when the queue is full.
    pub fn submit(
        &self,
        label: Option<String>,
        project: Arc<Project>,
        spec: ExecSpec,
        outputs: Vec<String>,
    ) -> Result<Arc<Job>, String> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.pending.len() >= self.max_pending {
            return Err(format!("the queue is full ({} jobs waiting)", g.pending.len()));
        }
        g.counter += 1;
        let id = format!("{}-{:x}{:04x}", self.prefix, nanos() & 0xffff_ffff_ffff, g.counter & 0xffff);
        let job = Arc::new(Job::new(id.clone(), label.unwrap_or_default(), project, spec, outputs));
        g.jobs.insert(id, job.clone());
        g.pending.push_back(job.clone());
        // forget the oldest finished jobs
        if g.jobs.len() > self.max_kept {
            let mut fin: Vec<(f64, String)> =
                g.jobs.values().filter(|j| j.state().finished()).map(|j| (j.submitted_unix, j.id.clone())).collect();
            fin.sort_by(|a, b| a.0.total_cmp(&b.0));
            let drop_n = g.jobs.len() - self.max_kept;
            for (_, id) in fin.into_iter().take(drop_n) {
                g.jobs.remove(&id);
            }
        }
        self.cv.notify_one();
        Ok(job)
    }

    pub fn get(&self, id: &str) -> Option<Arc<Job>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).jobs.get(id).cloned()
    }

    /// Cancels a queued or running job; a finished one is forgotten. Returns false for an unknown id.
    pub fn cancel_or_forget(&self, id: &str) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(job) = g.jobs.get(id).cloned() else { return false };
        if job.state().finished() {
            g.jobs.remove(id);
            return true;
        }
        job.cancel.store(true, Ordering::Relaxed);
        // a job still waiting never starts
        if let Some(pos) = g.pending.iter().position(|j| j.id == id) {
            g.pending.remove(pos);
            let mut ji = job.lock();
            ji.state = JobState::Cancelled;
            ji.finished = Some(Instant::now());
            job.cv.notify_all();
        }
        true
    }

    fn runner(self: Arc<Self>) {
        loop {
            let job = {
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if g.shutdown {
                        return;
                    }
                    if let Some(j) = g.pending.pop_front() {
                        g.running += 1;
                        break j;
                    }
                    g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            };
            run_job(&job, self.max_job_wall);
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.running = g.running.saturating_sub(1);
        }
    }
}

fn run_job(job: &Arc<Job>, max_job_wall: Option<Duration>) {
    {
        let mut g = job.lock();
        if g.state == JobState::Cancelled {
            return;
        }
        g.state = JobState::Running;
        g.started = Some(Instant::now());
        job.cv.notify_all();
    }
    let progress = |case: usize, f: f32| {
        let mut g = job.lock();
        match g.progress.iter_mut().find(|p| p.0 == case) {
            Some(p) => p.1 = f,
            None => g.progress.push((case, f)),
        }
    };
    let log = |case: usize, l: &str| {
        let mut g = job.lock();
        if g.log.len() < MAX_LOG {
            let name = job.project.cases.cases.get(case).map(|c| c.name.as_str()).unwrap_or("");
            let line =
                if job.spec.cases.len() > 1 && !name.is_empty() { format!("[{name}] {l}") } else { l.to_string() };
            g.log.push(line);
        }
    };
    let timed_out = Arc::new(AtomicBool::new(false));
    let results = if let Some(limit) = max_job_wall {
        let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let cancel_w = job.cancel.clone();
        let timed_w = timed_out.clone();
        let done_w = done_pair.clone();
        let watchdog = std::thread::Builder::new()
            .name(format!("omp-job-timeout-{}", job.id))
            .spawn(move || {
                let (m, cv) = &*done_w;
                let mut done = m.lock().unwrap_or_else(|e| e.into_inner());
                let deadline = Instant::now() + limit;
                while !*done {
                    let now = Instant::now();
                    if now >= deadline {
                        if !cancel_w.load(Ordering::Relaxed) {
                            timed_w.store(true, Ordering::SeqCst);
                            cancel_w.store(true, Ordering::SeqCst);
                        }
                        break;
                    }
                    let (g, _) = cv.wait_timeout(done, deadline - now).unwrap_or_else(|e| e.into_inner());
                    done = g;
                }
            })
            .ok();
        let res = execute(&job.project, &job.spec, &job.cancel, &progress, &log);
        {
            let (m, cv) = &*done_pair;
            let mut done = m.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            cv.notify_one();
        }
        if let Some(h) = watchdog {
            let _ = h.join();
        }
        res
    } else {
        execute(&job.project, &job.spec, &job.cancel, &progress, &log)
    };
    let mut g = job.lock();
    let hit_timeout = timed_out.load(Ordering::SeqCst);
    let cancelled = !hit_timeout && job.cancel.load(Ordering::Relaxed);
    let failed = hit_timeout || results.iter().any(|r| r.error.as_deref().is_some_and(|e| e != crate::run::STOPPED));
    g.error = if hit_timeout {
        let secs = max_job_wall.map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let msg = format!("job timed out after {secs:.2} s (worker --max-job-secs limit)");
        if g.log.len() < MAX_LOG {
            g.log.push(msg.clone());
        }
        Some(msg)
    } else {
        results.iter().find_map(|r| r.error.clone())
    };
    // "light": keep channels, curves and metrics only (no animation frames)
    g.results = if job.outputs.iter().any(|o| o == "light") {
        results.iter().map(super::summary::light).collect()
    } else {
        results
    };
    g.state = if cancelled {
        JobState::Cancelled
    } else if failed {
        JobState::Failed
    } else {
        JobState::Done
    };
    g.finished = Some(Instant::now());
    job.cv.notify_all();
}
