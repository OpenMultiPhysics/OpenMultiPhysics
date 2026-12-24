//! Background jobs: a bounded table of long-running operations that were started with the reserved argument
//! `background: true`, and the three tools that read and stop them (`job_status`, `job_result`, `job_cancel`).
//!
//! A job runs on a thread of its own, so the call that started it returns at once with the job id and the session stays
//! free for other calls. Locking: one mutex guards the table (states, texts, counters); it is held only to read or update
//! records, never while a job runs, and `job_result` waits on a condition variable of that mutex, which releases it while it
//! waits. The runner of a job is called with no lock held. The table keeps at most `max_finished` finished jobs (the one
//! that finished longest ago is dropped first) and `max_text_bytes` of their texts; at most `max_running` jobs run at once
//! and `max_queued` wait.
//!
//! A job belongs to the model session that started it (`owner`). While one of its jobs is queued or running, that session's
//! model is busy: the front end refuses foreground calls that change or run the model (see [`JobTable::active_for`]).

use super::args::{f_arg, s_arg, u_arg};
use super::ctx::Access;
use super::effect::Effect;
use super::registry::{ErrKind, OpEntry, OpError, RunCtl};
use serde_json::Value as Json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Longest result text a `job_result` call returns (characters); the rest is read with `offset`.
pub const RESULT_CHUNK: usize = 14_000;
/// Longest wait of one `job_result` call [s].
pub const MAX_WAIT_S: f64 = 120.0;

/// What a job runs: the operation, with the run control of the job.
pub type JobRunner = Box<dyn FnOnce(&RunCtl) -> Result<String, String> + Send + 'static>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JobState {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
    TimedOut,
}

impl JobState {
    pub fn is_finished(self) -> bool {
        !matches!(self, JobState::Queued | JobState::Running)
    }

    pub fn word(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Done => "done",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
            JobState::TimedOut => "timed out",
        }
    }
}

/// Bounds of a job table.
#[derive(Clone, Copy, Debug)]
pub struct JobLimits {
    /// jobs that run at the same time (`OMP_MCP_MAX_JOBS`, 1 to 4)
    pub max_running: usize,
    /// jobs that wait for a free slot
    pub max_queued: usize,
    /// finished jobs that are kept (the oldest are dropped first)
    pub max_finished: usize,
    /// characters of result text that the finished jobs hold together
    pub max_text_bytes: usize,
}

impl Default for JobLimits {
    fn default() -> Self {
        JobLimits { max_running: 1, max_queued: 4, max_finished: 20, max_text_bytes: 16 << 20 }
    }
}

impl JobLimits {
    pub fn from_env() -> Self {
        let mut l = JobLimits::default();
        if let Some(n) = std::env::var("OMP_MCP_MAX_JOBS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            l.max_running = n.clamp(1, 4);
        }
        l
    }
}

struct Job {
    id: String,
    seq: u64,
    tool: String,
    state: JobState,
    submitted: Instant,
    started: Option<Instant>,
    finished: Option<Instant>,
    /// overall fraction 0..1 and a short message, when the operation reports them
    progress: Option<(f32, String)>,
    /// the result text (or the error text of a failed job)
    text: Option<String>,
    exit: Option<i32>,
    cancel: Arc<AtomicBool>,
    /// set only by `cancel()` / `cancel_all()` (the cancel flag itself is also set by an operation's own time limit)
    cancel_requested: bool,
    /// the model session the job works on
    owner: usize,
    /// name of that session ("" for the default one), shown in the listings
    session: String,
    /// the server loop whose call started the job (0: none), so that a loop that ends stops only its own jobs
    origin: u64,
    /// order of finishing (eviction drops the smallest first)
    done_seq: u64,
    runner: Option<JobRunner>,
    /// the checkpoint file of the run, when it writes one (reported by `job_status` and `job_result`)
    checkpoint: Option<String>,
    /// the checkpoint file the table removes when the job is dropped (a file in the default checkpoint folder)
    checkpoint_discard: Option<std::path::PathBuf>,
    /// the checkpoint file itself (what a resume from this job reads)
    checkpoint_file: Option<std::path::PathBuf>,
}

struct Inner {
    next: u64,
    done: u64,
    jobs: Vec<Job>,
}

struct Shared {
    limits: JobLimits,
    inner: Mutex<Inner>,
    changed: Condvar,
}

/// The table of jobs of one process (or of one test).
#[derive(Clone)]
pub struct JobTable {
    shared: Arc<Shared>,
}

fn secs(d: Duration) -> String {
    format!("{:.1} s", d.as_secs_f64())
}

impl Inner {
    fn find(&mut self, id: &str) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|j| j.id == id)
    }

    fn running(&self) -> usize {
        self.jobs.iter().filter(|j| j.state == JobState::Running).count()
    }

    fn queued(&self) -> usize {
        self.jobs.iter().filter(|j| j.state == JobState::Queued).count()
    }

    /// Records that job `i` has finished (its state and text are set): the order of finishing decides eviction.
    fn mark_done(&mut self, i: usize) {
        self.done += 1;
        self.jobs[i].done_seq = self.done;
        self.jobs[i].finished = Some(Instant::now());
        self.jobs[i].runner = None;
    }

    /// Drops the finished jobs that finished longest ago while the table is over a limit.
    fn evict(&mut self, limits: &JobLimits) {
        loop {
            let finished: Vec<usize> = (0..self.jobs.len()).filter(|i| self.jobs[*i].state.is_finished()).collect();
            let bytes: usize = finished.iter().map(|i| self.jobs[*i].text.as_ref().map_or(0, |t| t.len())).sum();
            let over = finished.len() > limits.max_finished || (bytes > limits.max_text_bytes && finished.len() > 1);
            match finished.iter().min_by_key(|i| self.jobs[**i].done_seq) {
                Some(oldest) if over => {
                    let dropped = self.jobs.remove(*oldest);
                    if let Some(f) = dropped.checkpoint_discard {
                        let _ = std::fs::remove_file(f);
                    }
                }
                _ => break,
            }
        }
    }

    /// The next queued job to run, marked as running.
    fn take_next(&mut self) -> Option<(String, JobRunner, Arc<AtomicBool>)> {
        let j = self.jobs.iter_mut().find(|j| j.state == JobState::Queued)?;
        j.state = JobState::Running;
        j.started = Some(Instant::now());
        let runner = j.runner.take()?;
        Some((j.id.clone(), runner, j.cancel.clone()))
    }
}

impl Shared {
    fn set_progress(&self, id: &str, frac: f32, message: &str) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(j) = g.find(id) {
            j.progress = Some((frac.clamp(0.0, 1.0), message.to_string()));
        }
    }

    fn finish(self: &Arc<Self>, id: &str, result: Result<String, String>) {
        let next = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = g.jobs.iter().position(|j| j.id == id) {
                let requested = g.jobs[i].cancel_requested;
                let (state, text, exit) = classify_end(result, requested);
                let j = &mut g.jobs[i];
                j.state = state;
                j.text = Some(text);
                j.exit = Some(exit);
                g.mark_done(i);
            }
            g.evict(&self.limits);
            let next = if g.running() < self.limits.max_running { g.take_next() } else { None };
            self.changed.notify_all();
            next
        };
        if let Some((nid, runner, cancel)) = next {
            Self::spawn(self.clone(), nid, runner, cancel);
        }
    }

    /// Starts the thread of a job that is marked as running. No lock is held here or on the thread while the runner runs.
    fn spawn(shared: Arc<Shared>, id: String, runner: JobRunner, cancel: Arc<AtomicBool>) {
        let (sh, jid) = (shared.clone(), id.clone());
        let started = std::thread::Builder::new().name(format!("omp-job-{id}")).stack_size(64 << 20).spawn(move || {
            let progress: Arc<dyn Fn(f32, &str) + Send + Sync> = {
                let (sh, jid) = (sh.clone(), jid.clone());
                Arc::new(move |f, m| sh.set_progress(&jid, f, m))
            };
            let ctl = RunCtl { cancel, progress: Some(progress), deadline: None };
            CURRENT_JOB.with(|c| *c.borrow_mut() = Some(jid.clone()));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runner(&ctl)))
                .unwrap_or_else(|_| Err("the job panicked".to_string()));
            sh.finish(&jid, r);
        });
        if started.is_err() {
            shared.finish(&id, Err("cannot start a thread for the job".to_string()));
        }
    }
}

/// An operation that stops at its own time limit returns its partial report as a normal result that starts with this text
/// (`run_study` with `timeout_s`); the one place that knows the wording.
fn stopped_at_time_limit(text: &str) -> bool {
    text.starts_with("stopped after the") && text.lines().next().is_some_and(|l| l.contains("time limit"))
}

/// An operation that stopped because the cancel flag was set reports it as a normal result that starts with "cancelled".
fn reports_cancel(text: &str) -> bool {
    text.starts_with("cancelled")
}

/// State, text and exit code of a job that ended with `result`; `requested` tells that `job_cancel` was called.
fn classify_end(result: Result<String, String>, requested: bool) -> (JobState, String, i32) {
    match result {
        Ok(t) if stopped_at_time_limit(&t) => (JobState::TimedOut, t, ErrKind::TimedOut.exit_code()),
        Ok(t) if requested && reports_cancel(&t) => (JobState::Cancelled, t, ErrKind::Cancelled.exit_code()),
        Ok(t) => (JobState::Done, t, 0),
        Err(e) => {
            let kind = OpError::classify(e.clone()).kind;
            match kind {
                ErrKind::TimedOut => (JobState::TimedOut, e, kind.exit_code()),
                ErrKind::Cancelled => (JobState::Cancelled, e, kind.exit_code()),
                _ if requested => (JobState::Cancelled, e, ErrKind::Cancelled.exit_code()),
                _ => (JobState::Failed, e, kind.exit_code()),
            }
        }
    }
}

impl JobTable {
    pub fn new(limits: JobLimits) -> Self {
        JobTable { shared: Arc::new(Shared { limits, inner: Mutex::new(Inner { next: 1, done: 0, jobs: vec![] }), changed: Condvar::new() }) }
    }

    /// Starts `runner` as a job of operation `tool` on the model session `owner` (or queues it) and returns its id.
    pub fn submit(&self, tool: &str, owner: usize, runner: JobRunner) -> Result<String, String> {
        self.submit_in(tool, owner, "", runner)
    }

    /// [`JobTable::submit`] for a session with a name (shown in `job_status`).
    pub fn submit_in(&self, tool: &str, owner: usize, session: &str, runner: JobRunner) -> Result<String, String> {
        let sh = &self.shared;
        let (id, start) = {
            let mut g = sh.inner.lock().unwrap_or_else(|e| e.into_inner());
            let run_now = g.running() < sh.limits.max_running;
            if !run_now && g.queued() >= sh.limits.max_queued {
                return Err(format!(
                    "too many queued jobs ({}): job_status lists them; job_cancel one or wait for one to finish",
                    sh.limits.max_queued
                ));
            }
            let seq = g.next;
            g.next += 1;
            let id = format!("j{seq}");
            let cancel = Arc::new(AtomicBool::new(false));
            let now = Instant::now();
            let mut job = Job {
                id: id.clone(),
                seq,
                tool: tool.to_string(),
                state: if run_now { JobState::Running } else { JobState::Queued },
                submitted: now,
                started: run_now.then_some(now),
                finished: None,
                progress: None,
                text: None,
                exit: None,
                cancel: cancel.clone(),
                cancel_requested: false,
                owner,
                session: session.to_string(),
                origin: ORIGIN.with(|o| o.get()),
                done_seq: 0,
                runner: None,
                checkpoint: None,
                checkpoint_discard: None,
                checkpoint_file: None,
            };
            let start = if run_now {
                Some((runner, cancel))
            } else {
                job.runner = Some(runner);
                None
            };
            g.jobs.push(job);
            (id, start)
        };
        if let Some((runner, cancel)) = start {
            Shared::spawn(sh.clone(), id.clone(), runner, cancel);
        }
        Ok(id)
    }

    /// Sets the checkpoint file a job reports (the seam for runs that write one).
    pub fn set_checkpoint(&self, id: &str, path: &str) {
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(j) = g.find(id) {
            j.checkpoint = Some(path.to_string());
        }
    }

    /// Sets what a job reports about its checkpoint: the file, a text for `job_status` (the file and how far the run had
    /// come) and whether the table owns the file (it then removes it when the job is dropped from the table). `None`
    /// clears the report.
    pub fn set_checkpoint_report(&self, id: &str, report: Option<(&std::path::Path, &str, bool)>) {
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(j) = g.find(id) {
            j.checkpoint = report.map(|r| r.1.to_string());
            j.checkpoint_file = report.map(|r| r.0.to_path_buf());
            j.checkpoint_discard = report.filter(|r| r.2).map(|r| r.0.to_path_buf());
        }
    }

    /// The checkpoint file a job has reported (kept after the job ended), if any.
    pub fn checkpoint_file(&self, id: &str) -> Option<std::path::PathBuf> {
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.find(&Self::find_id(id)).and_then(|j| j.checkpoint_file.clone())
    }

    /// Records the progress of a running job (what an operation reports through its run control, for operations that
    /// have none).
    pub fn report_progress(&self, id: &str, frac: f32, message: &str) {
        self.shared.set_progress(id, frac, message);
    }

    fn describe(j: &Job) -> String {
        let now = Instant::now();
        let mut s = format!("job {}: {}, {}", j.id, j.tool, j.state.word());
        let session = if j.session.is_empty() { "default" } else { j.session.as_str() };
        match (j.started, j.finished) {
            (Some(a), Some(b)) => s += &format!(", ran {}", secs(b.duration_since(a))),
            (Some(a), None) => s += &format!(", {} elapsed", secs(now.duration_since(a))),
            (None, Some(_)) => s += ", never started",
            (None, None) => s += &format!(", waiting for {}", secs(now.duration_since(j.submitted))),
        }
        s.push('\n');
        s += &format!("  session: {session}\n");
        match (&j.progress, j.state) {
            (Some((f, m)), JobState::Running) => {
                s += &format!("  progress: {:.0} %{}\n", f * 100.0, if m.is_empty() { String::new() } else { format!(" ({m})") })
            }
            (None, JobState::Running) => s += "  progress: not reported by this operation\n",
            _ => {}
        }
        if let Some(c) = &j.checkpoint {
            s += &format!("  checkpoint: {c}\n");
        }
        if let Some(e) = j.exit {
            s += &format!("  exit code: {e}\n");
        }
        if j.state.is_finished() {
            s += &format!("  result: job_result {{job:\"{}\"}}\n", j.id);
        } else {
            s += &format!("  stop it with job_cancel {{job:\"{}\"}}\n", j.id);
        }
        s
    }

    fn find_id(raw: &str) -> String {
        let t = raw.trim();
        if t.chars().all(|c| c.is_ascii_digit()) && !t.is_empty() { format!("j{t}") } else { t.to_string() }
    }

    fn no_job(id: &str) -> String {
        format!(
            "no job '{id}'; jobs belong to the server process that started them (the app and a headless session keep separate tables); job_status without arguments lists the jobs of this one"
        )
    }

    /// The job that makes the model of session `owner` busy: the running one, else the first queued one.
    pub fn active_for(&self, owner: usize) -> Option<(String, String, JobState)> {
        let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mine = || g.jobs.iter().filter(|j| j.owner == owner && !j.state.is_finished());
        let j = mine().find(|j| j.state == JobState::Running).or_else(|| mine().next())?;
        Some((j.id.clone(), j.tool.clone(), j.state))
    }

    /// One job in detail, or a table of all of them.
    pub fn status(&self, id: Option<&str>) -> Result<String, String> {
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        match id {
            Some(raw) => {
                let id = Self::find_id(raw);
                let j = g.find(&id).ok_or_else(|| Self::no_job(&id))?;
                Ok(Self::describe(j))
            }
            None if g.jobs.is_empty() => Ok("no jobs".to_string()),
            None => {
                let now = Instant::now();
                let mut s = String::from("job   operation                state       time         session\n");
                for j in &g.jobs {
                    let t = match (j.started, j.finished) {
                        (Some(a), Some(b)) => secs(b.duration_since(a)),
                        (Some(a), None) => secs(now.duration_since(a)),
                        (None, Some(_)) => "never started".to_string(),
                        (None, None) => format!("waiting {}", secs(now.duration_since(j.submitted))),
                    };
                    let session = if j.session.is_empty() { "default" } else { j.session.as_str() };
                    s += &format!("{:<5} {:<24} {:<11} {:<12} {session}\n", j.id, j.tool, j.state.word(), t);
                }
                Ok(s)
            }
        }
    }

    /// The text of a finished job from `offset` (characters), at most [`RESULT_CHUNK`]; with `wait` a running job is
    /// waited for that long first. A job that failed or was cancelled answers with its error text, a job that stopped at
    /// its own time limit with the partial report it returned (as an error, so it is not taken for a complete run).
    pub fn result(&self, id: &str, wait: Duration, offset: usize) -> Result<String, String> {
        self.result_until(id, wait, offset, &AtomicBool::new(false))
    }

    /// [`JobTable::result`] that stops waiting when `stop` is set (a cancelled request): it then answers "cancelled".
    pub fn result_until(&self, id: &str, wait: Duration, offset: usize, stop: &AtomicBool) -> Result<String, String> {
        let id = Self::find_id(id);
        let deadline = Instant::now() + wait;
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(j) = g.find(&id) else {
                return Err(Self::no_job(&id));
            };
            if j.state.is_finished() {
                let text = j.text.clone().unwrap_or_default();
                let state = j.state;
                let ckpt = j.checkpoint.clone();
                let total = text.chars().count();
                let mut out: String = text.chars().skip(offset).take(RESULT_CHUNK).collect();
                let next = offset.saturating_add(RESULT_CHUNK);
                if let Some(more) = total.checked_sub(next).filter(|m| *m > 0) {
                    out += &format!("\n[... {more} more characters; call job_result with offset={next}]");
                }
                if offset == 0
                    && let Some(c) = ckpt
                {
                    out += &format!("\ncheckpoint: {c}");
                }
                return match state {
                    JobState::Done => Ok(out),
                    JobState::TimedOut => Err(format!("job {id} stopped at its time limit; partial result:\n{out}")),
                    _ => Err(if out.is_empty() { format!("job {id} {}", state.word()) } else { out }),
                };
            }
            if stop.load(Ordering::Relaxed) {
                return Err("cancelled".to_string());
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(format!(
                    "{}  not finished yet: poll again or wait with job_result {{job:\"{id}\", wait_s:30}}",
                    Self::describe(j)
                ));
            }
            // wake at least every 200 ms to look at `stop`
            let slice = left.min(Duration::from_millis(200));
            g = self.shared.changed.wait_timeout(g, slice).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Stops a job: a queued job is cancelled at once, a running one gets its cancel flag set (it ends when the operation
    /// notices); a finished job is left as it is.
    pub fn cancel(&self, id: &str) -> Result<String, String> {
        let id = Self::find_id(id);
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let i = g.jobs.iter().position(|j| j.id == id).ok_or_else(|| Self::no_job(&id))?;
        let state = g.jobs[i].state;
        let msg = match state {
            JobState::Queued => {
                let j = &mut g.jobs[i];
                j.cancel_requested = true;
                j.cancel.store(true, Ordering::Relaxed);
                j.state = JobState::Cancelled;
                j.text = Some("cancelled before it started".to_string());
                j.exit = Some(ErrKind::Cancelled.exit_code());
                g.mark_done(i);
                format!("job {id} cancelled (it had not started)")
            }
            JobState::Running => {
                let j = &mut g.jobs[i];
                j.cancel_requested = true;
                j.cancel.store(true, Ordering::Relaxed);
                format!("job {id}: cancel requested; job_status shows when it has stopped")
            }
            other => format!("job {id} already finished ({})", other.word()),
        };
        g.evict(&self.shared.limits);
        self.shared.changed.notify_all();
        Ok(msg)
    }

    /// Cancels every queued job and sets the cancel flag of every running one; returns how many jobs it touched.
    pub fn cancel_all(&self) -> usize {
        let ids: Vec<String> = {
            let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.jobs.iter().filter(|j| !j.state.is_finished()).map(|j| j.id.clone()).collect()
        };
        ids.iter().filter(|id| self.cancel(id).is_ok()).count()
    }

    /// Like [`JobTable::cancel_all`] for the jobs started under `origin` only.
    pub fn cancel_origin(&self, origin: u64) -> usize {
        let ids: Vec<String> = {
            let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.jobs.iter().filter(|j| j.origin == origin && !j.state.is_finished()).map(|j| j.id.clone()).collect()
        };
        ids.iter().filter(|id| self.cancel(id).is_ok()).count()
    }

    /// The queued and running jobs of session `owner` as (id, operation), oldest first.
    pub fn unfinished_for(&self, owner: usize) -> Vec<(String, String)> {
        let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<(u64, String, String)> =
            g.jobs.iter().filter(|j| j.owner == owner && !j.state.is_finished()).map(|j| (j.seq, j.id.clone(), j.tool.clone())).collect();
        v.sort();
        v.into_iter().map(|(_, id, tool)| (id, tool)).collect()
    }

    /// Cancels every queued job of session `owner` and sets the cancel flag of every running one; returns the jobs it
    /// touched as (id, operation).
    pub fn cancel_owner(&self, owner: usize) -> Vec<(String, String)> {
        let mine = self.unfinished_for(owner);
        mine.into_iter().filter(|(id, _)| self.cancel(id).is_ok()).collect()
    }

    /// [`JobTable::wait_idle`] for the jobs of session `owner` only.
    pub fn wait_owner_idle(&self, owner: usize, grace: Duration) -> bool {
        self.wait_idle_where(grace, |j| j.owner == owner)
    }

    /// Waits until no job is running or queued, at most `grace`; returns whether the table is idle.
    pub fn wait_idle(&self, grace: Duration) -> bool {
        self.wait_idle_where(grace, |_| true)
    }

    /// [`JobTable::wait_idle`] for the jobs started under `origin` only.
    pub fn wait_origin_idle(&self, origin: u64, grace: Duration) -> bool {
        self.wait_idle_where(grace, |j| j.origin == origin)
    }

    fn wait_idle_where(&self, grace: Duration, pick: impl Fn(&Job) -> bool) -> bool {
        let deadline = Instant::now() + grace;
        let mut g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if !g.jobs.iter().any(|j| !j.state.is_finished() && pick(j)) {
                return true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            g = self.shared.changed.wait_timeout(g, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Number of jobs in the table (any state).
    pub fn len(&self) -> usize {
        self.shared.inner.lock().unwrap_or_else(|e| e.into_inner()).jobs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Ids of the jobs, oldest submission first.
    pub fn ids(&self) -> Vec<String> {
        let g = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<(u64, String)> = g.jobs.iter().map(|j| (j.seq, j.id.clone())).collect();
        v.sort();
        v.into_iter().map(|x| x.1).collect()
    }
}

thread_local! {
    static CURRENT_JOB: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// The id of the job that runs on this thread (`None` outside a job): lets an operation report its checkpoint file to the
/// job table ([`JobTable::set_checkpoint_report`]).
pub fn current_job_id() -> Option<String> {
    CURRENT_JOB.with(|c| c.borrow().clone())
}

thread_local! {
    static ORIGIN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A new number for a server loop to tag the jobs it starts with (see [`set_origin`]).
pub fn new_origin() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Tags the jobs submitted from this thread with `origin` (the thread of a server loop that runs its calls).
pub fn set_origin(origin: u64) {
    ORIGIN.with(|o| o.set(origin));
}

/// The table of this process.
pub fn global() -> &'static JobTable {
    static TABLE: OnceLock<JobTable> = OnceLock::new();
    TABLE.get_or_init(|| JobTable::new(JobLimits::from_env()))
}

/// The error a foreground call gets while a job of its session is queued or running: that call would change or run the
/// model the job works on.
pub fn busy_error(table: &JobTable, owner: usize, sessions_available: bool) -> Option<String> {
    let (id, tool, state) = table.active_for(owner)?;
    let is = if state == JobState::Queued { "queued" } else { "running" };
    Some(format!(
        "job {id} ({tool}) is {is} on this model; wait for it (job_result {{job: '{id}', wait_s: 60}}) or stop it (job_cancel {{job: '{id}'}}) before changing or running the model{}",
        if sessions_available {
            "; or keep working on a copy: open_session {fork_default: true}, then pass the id it returns as 'session'"
        } else {
            ""
        }
    ))
}

fn job_arg(a: &Json) -> Result<&str, String> {
    s_arg(a, "job").ok_or_else(|| "give the job id ('job', as in j3)".to_string())
}

fn job_status(a: &Json) -> Result<String, String> {
    global().status(s_arg(a, "job"))
}

fn job_result(_acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let wait = f_arg(a, "wait_s")?.unwrap_or(0.0);
    if !(0.0..=MAX_WAIT_S).contains(&wait) {
        return Err(format!("'wait_s' must be between 0 and {MAX_WAIT_S} seconds"));
    }
    global().result_until(job_arg(a)?, Duration::from_secs_f64(wait), u_arg(a, "offset")?.unwrap_or(0), cancel)
}

fn job_cancel(a: &Json) -> Result<String, String> {
    global().cancel(job_arg(a)?)
}

/// The three job tools.
pub fn entries() -> Vec<OpEntry> {
    vec![
        OpEntry::direct_args(
            "job_status",
            Effect::ReadOnly,
            "State of the background jobs. Every long-running operation (one that runs a simulation or study: run_study, run_doe, run_optimization, run_monte_carlo, run_reliability, run_mop, and the other run / train / verify tools that accept it) called with the reserved argument background: true returns a job id at once instead of waiting; this tool shows one job (state, time, progress when the operation reports it, exit code) or, without 'job', a table of all jobs. Finished jobs are kept until the table's limit (20 jobs) drops the one that finished longest ago. Jobs belong to the server process that started them. While a job is queued or running, the model of its session is busy: calls that edit, replace or run the model are refused with the job's id (read-only calls, the job tools and further background: true calls still work; queued jobs run one after another). In the app, edits made by hand in the window while a job runs are not detected; avoid them until it ends.",
            crate::mcp_tool_args! {
                job: string => "job id as returned when the job was started, e.g. j3 (default: list all jobs)",
            },
            job_status,
        ),
        OpEntry::direct(
            "job_result",
            Effect::ReadOnly,
            "The result of a background job: the text the foreground call would have returned. A failed or cancelled job answers with its error text; a job that stopped at its own time limit answers with its partial report as an error. A job that is still running answers with its state after 'wait_s' seconds. Long results are clipped at 14000 characters; read the rest with 'offset'.",
            crate::mcp_tool_args! {
                req job: string => "job id, e.g. j3",
                wait_s: number => "seconds to wait for a running job to finish (0 to 120, default 0)",
                offset: integer => "first character of the result to return (default 0)",
            },
            job_result,
        ),
        // `Files`: not read-only (it stops a run, so a client must not auto-approve it as a read) and not an edit of the model
        OpEntry::direct_args(
            "job_cancel",
            Effect::Files,
            "Stops a background job: a queued job is cancelled at once, a running job gets its cancel flag set and ends when the operation notices (job_status shows it). A job that has finished is left as it is.",
            crate::mcp_tool_args! {
                req job: string => "job id, e.g. j3",
            },
            job_cancel,
        ),
    ]
}
