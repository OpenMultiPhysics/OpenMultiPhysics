//! Periodic checkpoints of long runs started through the tool layer, and the resume of a transient run from one.
//!
//! A run that was asked for checkpoints (`checkpoint_every_s`, `checkpoint_path` on `run_study`, `run_doe`,
//! `run_optimization`) writes what it has computed so far to a results file (`.ompr`) on a timer, from the stream of live
//! messages of the run: no solver code is involved, and a run that was not asked for them takes the path it always took. A
//! checkpoint holds the model, the channels and samples up to the last one, the metrics and the log, never the frames. A
//! case that was still running is marked with a [`PartialInfo`] (time done of time end, why the file was written), so that
//! opening the file shows it is partial; a finished case carries no marker.
//!
//! The file is written to a temporary file of the same folder, flushed, and renamed over the previous checkpoint, so a
//! reader sees either the previous or the new file. Writes happen on the thread of the run, one after the other. When a write
//! costs more than 5 % of the interval the interval doubles. The files of the default folder
//! (`<temp>/omp-checkpoints/`) are removed when the run finishes or its job is dropped, and by a sweep of files older than
//! 7 days when a run starts; a file at a path given by the caller is never swept or removed.
//!
//! Resume ([`plan_resume`]): a transient run continues from the last sample of a checkpoint. The states that a checkpoint
//! restores are the temperatures of thermal masses and the capacitor voltages, inductor currents and battery charges of
//! circuits; a model with any other component that holds a state is refused. The clock of the continued run starts at the
//! time of the checkpoint (inputs that depend on the time see the true time) and the result is the series of the checkpoint
//! followed by the continued samples ([`stitch`]).

use crate::model::{Project, StudyKind};
use crate::run::{CaseResult, PartialInfo};
use omp_core::ops::args::{f_arg, s_arg};
use serde_json::Value as Json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

/// Interval of a checkpoint request that gives only a path [s].
pub const DEFAULT_EVERY_S: f64 = 60.0;
/// Shortest interval a caller may ask for [s].
pub const MIN_EVERY_S: f64 = 5.0;
/// Age after which the files of the default folder are swept [days].
pub const KEEP_DAYS: u64 = 7;
/// Share of the interval a write may cost before the interval doubles.
const COST_LIMIT: f64 = 0.05;

/// Shortest interval once [`lower_min_interval_for_tests`] was called [s].
const TEST_MIN_EVERY_S: f64 = 0.01;

/// Set for the rest of the process by [`lower_min_interval_for_tests`].
static MIN_LOWERED: AtomicBool = AtomicBool::new(false);

/// Lowers the shortest accepted interval to 0.01 s for the rest of the process, so that tests of a run of seconds need not
/// wait for 5 s. It is one fixed value that is never reset, so concurrent tests cannot disturb each other. Not an
/// argument of any tool and not meant for applications.
#[doc(hidden)]
pub fn lower_min_interval_for_tests() {
    MIN_LOWERED.store(true, Ordering::Relaxed);
}

fn min_interval() -> f64 {
    if MIN_LOWERED.load(Ordering::Relaxed) {
        TEST_MIN_EVERY_S
    } else {
        MIN_EVERY_S
    }
}

/// What a call asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Opts {
    /// seconds between two writes
    pub every_s: f64,
    /// the file to write; `None`: a file of the default folder
    pub path: Option<PathBuf>,
}

/// The checkpoint request of a call: `None` when neither `checkpoint_every_s` nor `checkpoint_path` is given. A path
/// without an interval means every [`DEFAULT_EVERY_S`] s.
pub fn opts_from_args(a: &Json) -> Result<Option<Opts>, String> {
    let every = f_arg(a, "checkpoint_every_s")?;
    let path = s_arg(a, "checkpoint_path").map(str::trim).filter(|s| !s.is_empty());
    if every.is_none() && path.is_none() {
        return Ok(None);
    }
    let min = min_interval();
    let every_s = match every {
        Some(v) if v.is_finite() && v >= min => v,
        Some(v) => {
            return Err(format!(
                "'checkpoint_every_s' must be at least {min} s (got {v}); leave it out to write no checkpoints"
            ));
        }
        None => DEFAULT_EVERY_S,
    };
    let path = match path {
        Some(p) => {
            let p = PathBuf::from(p);
            if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("ompr")) {
                return Err(format!("'checkpoint_path' must end in .ompr (got '{}')", p.display()));
            }
            if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty())
                && !parent.is_dir()
            {
                return Err(format!("folder {} of 'checkpoint_path' does not exist", parent.display()));
            }
            Some(p)
        }
        None => None,
    };
    Ok(Some(Opts { every_s, path }))
}

/// The folder of the checkpoints that the caller did not place.
pub fn default_dir() -> PathBuf {
    std::env::temp_dir().join("omp-checkpoints")
}

/// Whether a write is due `elapsed_s` after the previous one.
pub fn is_due(elapsed_s: f64, interval_s: f64) -> bool {
    elapsed_s >= interval_s
}

/// The interval after a write that cost `write_cost_s`: doubled when the write took more than 5 % of the interval,
/// otherwise unchanged. It never shortens.
pub fn next_interval(interval_s: f64, write_cost_s: f64) -> f64 {
    if write_cost_s > COST_LIMIT * interval_s { interval_s * 2.0 } else { interval_s }
}

/// Removes the checkpoint files (`.ompr`) and leftover temporary files of `dir` that were last changed more than
/// `max_age` before `now`; returns how many it removed. Other files are left alone.
pub fn sweep(dir: &Path, max_age: Duration, now: SystemTime) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    let mut removed = 0;
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !(name.ends_with(".ompr") || name.contains(".ckpt-tmp")) {
            continue;
        }
        let Ok(meta) = e.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        let old = meta.modified().ok().and_then(|m| now.duration_since(m).ok()).is_some_and(|age| age > max_age);
        if old && std::fs::remove_file(e.path()).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Sweeps the default folder of files older than [`KEEP_DAYS`] days.
pub fn sweep_default() -> usize {
    sweep(&default_dir(), Duration::from_secs(KEEP_DAYS * 86_400), SystemTime::now())
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Writes `path` through a temporary file of the same folder: `write` fills the temporary file, which is flushed to disk and
/// renamed over `path`. When `write` fails the temporary file is removed and a previous file at `path` is untouched.
pub fn atomic_write(path: &Path, write: impl FnOnce(&Path) -> Result<(), String>) -> Result<(), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("checkpoint.ompr");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{name}.ckpt-tmp.{}.{seq}", std::process::id()));
    let result = (|| {
        write(&tmp)?;
        std::fs::File::open(&tmp)
            .and_then(|f| f.sync_all())
            .map_err(|e| format!("cannot flush '{}': {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("cannot rename '{}' to '{}': {e}", tmp.display(), path.display()))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    } else if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        // make the rename itself durable; not every platform can open a folder
        let _ = std::fs::File::open(dir).and_then(|d| d.sync_all());
    }
    result
}

/// The state of the checkpoints of one run: where they go, when the next one is due, what the job table is told.
pub struct Writer {
    path: PathBuf,
    owned: bool,
    every_s: f64,
    last: Instant,
    job: Option<String>,
    /// (time done, time end, reason) of the last write
    last_note: Option<(f64, f64, String)>,
    written: usize,
}

impl Writer {
    /// Starts the checkpoints of a run of `tool`. Without a path of the caller a new file of the default folder is chosen
    /// (and old files of that folder are swept).
    pub fn start(tool: &str, o: &Opts) -> Result<Writer, String> {
        let job = omp_core::ops::job::current_job_id();
        let (path, owned) = match &o.path {
            Some(p) => (p.clone(), false),
            None => {
                let dir = default_dir();
                std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create '{}': {e}", dir.display()))?;
                sweep_default();
                let stamp = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
                let name = format!(
                    "{}-{tool}-{}-{stamp}.ompr",
                    job.as_deref().unwrap_or("run"),
                    std::process::id()
                );
                (dir.join(name), true)
            }
        };
        Ok(Writer { path, owned, every_s: o.every_s, last: Instant::now(), job, last_note: None, written: 0 })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Seconds between two writes now (grows when writes are slow).
    pub fn interval_s(&self) -> f64 {
        self.every_s
    }

    pub fn written(&self) -> usize {
        self.written
    }

    pub fn due(&self) -> bool {
        is_due(self.last.elapsed().as_secs_f64(), self.every_s)
    }

    /// Writes a checkpoint: `fill` writes the file it is given. Records the cost and adapts the interval, and tells the job
    /// table (when the run is a job) where the checkpoint is and how far the run had come.
    pub fn write(
        &mut self,
        reason: &str,
        t_done: f64,
        t_end: f64,
        fill: impl FnOnce(&Path) -> Result<(), String>,
    ) -> Result<(), String> {
        let t0 = Instant::now();
        atomic_write(&self.path, fill)?;
        let cost = t0.elapsed().as_secs_f64();
        self.every_s = next_interval(self.every_s, cost);
        self.last = Instant::now();
        self.written += 1;
        self.last_note = Some((t_done, t_end, reason.to_string()));
        self.report();
        Ok(())
    }

    fn report(&self) {
        let (Some(id), Some(text)) = (&self.job, self.note()) else { return };
        omp_core::ops::job::global().set_checkpoint_report(id, Some((self.path.as_path(), text.as_str(), self.owned)));
    }

    /// "<file> (time done of time end, reason)" of the last write.
    pub fn note(&self) -> Option<String> {
        let (done, end, why) = self.last_note.as_ref()?;
        Some(format!(
            "{} ({} of {} written, {why})",
            self.path.display(),
            crate::model::fmt_num(*done),
            crate::model::fmt_num(*end)
        ))
    }

    /// The run finished normally. A file of the default folder is removed; a file of the caller stays as the last write made
    /// it (the caller writes the complete results there before this).
    pub fn finished(&mut self) {
        if self.owned {
            let _ = std::fs::remove_file(&self.path);
            if let Some(id) = &self.job {
                omp_core::ops::job::global().set_checkpoint_report(id, None);
            }
        } else if let Some(id) = &self.job {
            let text = format!("{} (finished run)", self.path.display());
            omp_core::ops::job::global().set_checkpoint_report(id, Some((self.path.as_path(), text.as_str(), false)));
        }
    }

    pub fn is_owned(&self) -> bool {
        self.owned
    }
}

/// The text a result gets from a run that stopped early: where the last checkpoint is.
pub fn stopped_note(w: &Writer) -> Option<String> {
    let note = w.note()?;
    Some(format!("last checkpoint: {note}"))
}

// ---------------------------------------------------------------------------------------------------------------
// Partial results of a transient run
// ---------------------------------------------------------------------------------------------------------------

/// Time of the last sample of `r` (0 when it has none).
pub fn last_time(r: &CaseResult) -> f64 {
    r.sample_count().checked_sub(1).and_then(|i| r.time_at(i)).unwrap_or(0.0)
}

/// True for a transient result that stopped before `t_end` (a cancelled run keeps the steps it computed).
pub fn short_of_end(r: &CaseResult, t_end: f64) -> bool {
    r.kind == StudyKind::Transient && r.sample_count() > 0 && last_time(r) < t_end - 1e-9 * t_end.abs().max(1e-12)
}

/// A copy of `r` for a checkpoint file: without frames. With `reason`, the copy is marked as partial.
pub fn for_file(r: &CaseResult, t_end: f64, reason: Option<&str>) -> CaseResult {
    let mut c = r.clone();
    c.frames.clear();
    c.flow_frames.clear();
    c.mag = None;
    c.mag_3d = None;
    match reason {
        Some(why) => c.set_partial(PartialInfo {
            t_done: last_time(r),
            t_end,
            reason: why.to_string(),
            written_at: crate::attest::utc_string(
                SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
            ),
        }),
        None => c.clear_partial(),
    }
    c
}

/// One line that tells a reader of a result that it was written part-way; `None` for a finished result.
pub fn partial_note(r: &CaseResult) -> Option<String> {
    let p = r.partial_info()?;
    Some(format!(
        "PARTIAL: written while the run was going on ({}): done to t = {} s of {} s, written {}",
        p.reason,
        crate::model::fmt_num(p.t_done),
        crate::model::fmt_num(p.t_end),
        p.written_at
    ))
}

// ---------------------------------------------------------------------------------------------------------------
// Resume
// ---------------------------------------------------------------------------------------------------------------

/// Kinds whose state a checkpoint restores (thermal masses, capacitors, inductors, batteries) and kinds that hold no state
/// of their own, so that a model of them can be continued from the restored states.
const RESUMABLE_KINDS: &[&str] = &[
    "th_mass",
    "th_conduction",
    "th_convection",
    "th_radiation",
    "th_heat_source",
    "th_temperature",
    "el_resistor",
    "el_capacitor",
    "el_inductor",
    "el_battery",
    "el_vsource",
    "el_isource",
    "el_ground",
    "el_ammeter",
    "el_voltmeter",
];

/// Names of the components of `p` whose state a checkpoint does not restore.
pub fn resume_blockers(p: &Project) -> Vec<String> {
    p.components.iter().filter(|c| !RESUMABLE_KINDS.contains(&c.kind.as_str())).map(|c| c.name.clone()).collect()
}

/// Cumulative channels: integrals that a continued run starts again at 0.
const CUMULATIVE: &[&str] = &[
    "heat transferred",
    "heat energy",
    "energy input",
    "energy delivered",
    "electrical energy",
    "charge delivered",
    "heat released",
];

/// What [`plan_resume`] decided.
pub struct ResumePlan {
    /// the model to run: states restored, `t_end` shortened by the time done, no restart file
    pub project: Project,
    /// the case of the checkpoint
    pub case: usize,
    /// time of the last sample of the checkpoint [s]
    pub t_done: f64,
    /// end time of the study [s]
    pub t_end: f64,
    /// the checkpoint's case up to `t_done`
    pub head: CaseResult,
    /// the checkpoint file the run continues
    pub source: PathBuf,
}

fn same_model(cp: &Project, cur: &Project) -> Result<(), String> {
    let mut only_cp = Vec::new();
    let mut only_cur = Vec::new();
    let mut kind_changed = Vec::new();
    for c in &cp.components {
        match cur.components.iter().find(|x| x.name == c.name) {
            None => only_cp.push(c.name.clone()),
            Some(x) if x.kind != c.kind => kind_changed.push(format!("{} ({} -> {})", c.name, c.kind, x.kind)),
            _ => {}
        }
    }
    for c in &cur.components {
        if !cp.components.iter().any(|x| x.name == c.name) {
            only_cur.push(c.name.clone());
        }
    }
    if only_cp.is_empty() && only_cur.is_empty() && kind_changed.is_empty() {
        return Ok(());
    }
    let mut parts = Vec::new();
    if !only_cp.is_empty() {
        parts.push(format!("only in the checkpoint: {}", only_cp.join(", ")));
    }
    if !only_cur.is_empty() {
        parts.push(format!("only in the current model: {}", only_cur.join(", ")));
    }
    if !kind_changed.is_empty() {
        parts.push(format!("kind changed: {}", kind_changed.join(", ")));
    }
    Err(format!(
        "the checkpoint was written for a different model ({}); resume needs the model the checkpoint was taken from",
        parts.join("; ")
    ))
}

/// Resolves `from` (a checkpoint file, or the id of a job that wrote one) to a file.
fn resolve_source(from: &str) -> Result<PathBuf, String> {
    let from = from.trim();
    let as_path = PathBuf::from(from);
    if as_path.is_file() {
        return Ok(as_path);
    }
    let looks_like_job = {
        let t = from.strip_prefix('j').unwrap_or(from);
        !t.is_empty() && t.chars().all(|c| c.is_ascii_digit())
    };
    if looks_like_job {
        return match omp_core::ops::job::global().checkpoint_file(from) {
            Some(f) if f.is_file() => Ok(f),
            Some(f) => Err(format!("the checkpoint of job {from} ({}) no longer exists", f.display())),
            None => Err(format!("job {from} has no checkpoint (it was started without checkpoint_every_s, or it is not in the table)")),
        };
    }
    Err(format!("resume_from '{from}' is neither a checkpoint file nor a job id (j3)"))
}

/// Plans the continuation of the transient run that the checkpoint `from` (a file, or a job id) holds, for the model `cur`.
/// `case` picks the case when the file holds several partial ones.
pub fn plan_resume(cur: &Project, from: &str, case: Option<usize>) -> Result<ResumePlan, String> {
    if cur.study.kind != StudyKind::Transient {
        return Err("resume works for transient studies only".into());
    }
    // before the file is read: whatever the file holds, these components cannot be continued
    let blockers = resume_blockers(cur);
    if !blockers.is_empty() {
        return Err(format!(
            "cannot resume: the state of {} is not stored in a checkpoint (only thermal masses, capacitors, inductors and batteries, with their resistive and source companions, are restored); run the study again from t = 0",
            blockers.join(", ")
        ));
    }
    let source = resolve_source(from)?;
    let (cp_project, results, _, _) =
        crate::run::load_file_full(&source).map_err(|e| format!("cannot read the checkpoint '{}': {e}", source.display()))?;
    let pick = |r: &&CaseResult| r.partial_info().is_some() && case.is_none_or(|c| r.case == c);
    let partial: Vec<&CaseResult> = results.iter().filter(pick).collect();
    let head = match partial.as_slice() {
        [one] => (*one).clone(),
        [] => {
            return Err(format!(
                "'{}' holds no partial run{} (a file saved after a finished or stopped run has no partial marker; only a checkpoint written during a run can be resumed)",
                source.display(),
                case.map(|c| format!(" for case {c}")).unwrap_or_default()
            ));
        }
        many => {
            let list: Vec<String> = many.iter().map(|r| r.case.to_string()).collect();
            return Err(format!(
                "the checkpoint holds {} partial cases ({}); give the case to resume with 'cases': [n]",
                many.len(),
                list.join(", ")
            ));
        }
    };
    let info = head.partial_info().ok_or("the checkpoint has no partial marker")?;
    if cp_project.study.kind != StudyKind::Transient || head.kind != StudyKind::Transient {
        return Err("the checkpoint is not of a transient study".into());
    }
    same_model(&cp_project, cur)?;
    let st = &cur.study;
    if st.substeps.mode != crate::model::SteppingMode::Fixed {
        return Err("cannot resume a study with adaptive or multi-rate stepping; use the fixed step (stepping_mode fixed)".into());
    }
    if st.auto_stop_periodic {
        return Err("cannot resume a study with the periodic steady-state stop (auto_stop_periodic)".into());
    }
    if (st.dt - cp_project.study.dt).abs() > 1e-12 * st.dt.abs().max(1e-300) {
        return Err(format!(
            "the step differs from the checkpoint's (dt {} s now, {} s in the checkpoint); resume needs the same step",
            crate::model::fmt_num(st.dt),
            crate::model::fmt_num(cp_project.study.dt)
        ));
    }
    let n_head = head.sample_count();
    if n_head == 0 || head.channels.is_empty() || (0..head.channels.len()).any(|i| head.channel_len(i) != n_head) {
        return Err("the checkpoint holds no samples to continue from".into());
    }
    let t_done = last_time(&head);
    if (t_done - info.t_done).abs() > 1e-9 * t_done.abs().max(1.0) {
        return Err(format!(
            "the checkpoint is inconsistent: its last sample is at {} s but it says {} s",
            crate::model::fmt_num(t_done),
            crate::model::fmt_num(info.t_done)
        ));
    }
    let t_end = st.t_end;
    // The steps left are counted as the uninterrupted run counts them (`ceil(t_end / dt)` steps in all), not taken from
    // the difference of two times: the checkpoint time is a sum of many steps and carries its rounding, which would add
    // or lose a step.
    let n_total = (t_end / st.dt).ceil().max(1.0);
    let n_done = (t_done / st.dt).round();
    let n_left = n_total - n_done;
    if n_left < 1.0 {
        return Err(format!(
            "the study ends at {} s, not after the checkpoint's {} s; nothing to resume",
            crate::model::fmt_num(t_end),
            crate::model::fmt_num(t_done)
        ));
    }
    let state = crate::run::checkpoint_from_result(cur, &head);
    let mut project = crate::run::apply_checkpoint_to_project(cur, &state);
    // a duration whose step count is exactly `n_left`
    let mut left = n_left * st.dt;
    if (left / st.dt).ceil() != n_left {
        left = (n_left - 0.5) * st.dt;
    }
    project.study.t_end = left;
    project.study.restart_file.clear();
    Ok(ResumePlan { project, case: head.case, t_done, t_end, head, source })
}

/// The series of `head` (up to the checkpoint) followed by the samples of `new` after its first one (the first sample of
/// the continued run repeats the state of the checkpoint). Cumulative channels continue from the value at the checkpoint.
/// The result keeps the metrics and the error of `new`; views that were built for one of the two parts only and the
/// frames are left out, and the log says where the run was resumed.
pub fn stitch(head: &CaseResult, new: &CaseResult, source: &Path) -> Result<CaseResult, String> {
    if new.sample_count() == 0 || new.channels.is_empty() {
        let why = new.error.clone().unwrap_or_else(|| "it produced no samples".into());
        return Err(format!("the resumed run did not run: {why}"));
    }
    let t_done = last_time(head);
    let mut out = new.clone();
    let mut time = head.time_cow().into_owned();
    time.extend(new.time_cow().iter().skip(1));
    out.time = time;
    out.data = Vec::with_capacity(head.channels.len());
    out.channels = head.channels.clone();
    for (i, ch) in head.channels.iter().enumerate() {
        let j = new
            .channels
            .iter()
            .position(|c| c.comp == ch.comp && c.name == ch.name)
            .ok_or_else(|| format!("channel {} / {} of the checkpoint is not in the resumed run", ch.comp, ch.name))?;
        let mut col = head.channel_cow(i).into_owned();
        let tail = new.channel_cow(j);
        if tail.is_empty() {
            return Err(format!("the resumed run has no samples of {} / {}", ch.comp, ch.name));
        }
        if CUMULATIVE.contains(&ch.name.as_str()) {
            let (base, start) = (col.last().copied().unwrap_or(0.0), tail[0]);
            col.extend(tail.iter().skip(1).map(|v| base + (v - start)));
        } else {
            col.extend(tail.iter().skip(1));
        }
        out.data.push(col);
    }
    out.frames.clear();
    out.flow_frames.clear();
    out.circ = None;
    out.mech = None;
    out.therm = None;
    out.store = None;
    out.clear_partial();
    out.bump_store_generation();
    out.wall_time = head.wall_time + new.wall_time;
    let mut log = head.log.clone();
    log.push(format!(
        "resumed from '{}' at t = {} s (checkpoint written {})",
        source.display(),
        crate::model::fmt_num(t_done),
        head.partial_info().map(|p| p.written_at).unwrap_or_default()
    ));
    log.extend(new.log.iter().cloned());
    out.log = log;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn interval_doubles_only_when_a_write_costs_more_than_five_percent() {
        assert_eq!(next_interval(60.0, 2.9), 60.0);
        assert_eq!(next_interval(60.0, 3.1), 120.0);
        assert_eq!(next_interval(120.0, 3.1), 120.0);
        assert_eq!(next_interval(5.0, 0.3), 10.0);
        assert!(!is_due(59.9, 60.0));
        assert!(is_due(60.0, 60.0));
    }

    #[test]
    fn arguments_are_optional_and_checked() {
        assert_eq!(opts_from_args(&json!({})).unwrap(), None);
        assert_eq!(opts_from_args(&json!({"checkpoint_every_s": 30})).unwrap(), Some(Opts { every_s: 30.0, path: None }));
        let e = opts_from_args(&json!({"checkpoint_every_s": 2})).unwrap_err();
        assert!(e.contains("at least 5 s"), "{e}");
        let e = opts_from_args(&json!({"checkpoint_path": "x.json"})).unwrap_err();
        assert!(e.contains(".ompr"), "{e}");
        let p = std::env::temp_dir().join(format!("omp_ck_opts_{}.ompr", std::process::id()));
        let o = opts_from_args(&json!({"checkpoint_path": p.display().to_string()})).unwrap().unwrap();
        assert_eq!(o.every_s, DEFAULT_EVERY_S);
        assert_eq!(o.path, Some(p));
    }

    #[test]
    fn a_failed_write_leaves_the_previous_file_and_no_temporary_file() {
        let d = std::env::temp_dir().join(format!("omp_ck_atomic_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("c.ompr");
        atomic_write(&f, |t| std::fs::write(t, b"first").map_err(|e| e.to_string())).unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"first");
        // a write that dies half way: it has written to the temporary file and fails
        let r = atomic_write(&f, |t| {
            std::fs::write(t, b"sec").map_err(|e| e.to_string())?;
            Err("interrupted".to_string())
        });
        assert_eq!(r.unwrap_err(), "interrupted");
        assert_eq!(std::fs::read(&f).unwrap(), b"first", "the previous checkpoint must stay");
        let left: Vec<String> =
            std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, vec!["c.ompr".to_string()], "no temporary file may stay: {left:?}");
        atomic_write(&f, |t| std::fs::write(t, b"second").map_err(|e| e.to_string())).unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"second");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_sweep_removes_old_checkpoints_only() {
        let d = std::env::temp_dir().join(format!("omp_ck_sweep_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for n in ["old.ompr", "other.txt", ".x.ompr.ckpt-tmp.1.2"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        // "now" is eight days ahead: everything counts as old, but only checkpoint files may go
        let later = SystemTime::now() + Duration::from_secs(8 * 86_400);
        assert_eq!(sweep(&d, Duration::from_secs(7 * 86_400), later), 2);
        assert!(d.join("other.txt").exists());
        assert!(!d.join("old.ompr").exists());
        // fresh files stay
        std::fs::write(d.join("new.ompr"), b"x").unwrap();
        assert_eq!(sweep(&d, Duration::from_secs(7 * 86_400), SystemTime::now()), 0);
        assert!(d.join("new.ompr").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_study_tools_take_the_optional_arguments_and_nothing_else_changed() {
        let defs = crate::mcp::tools::tool_defs();
        for tool in ["run_study", "run_doe", "run_optimization", "run_monte_carlo", "run_reliability", "run_mop"] {
            let d = defs.iter().find(|d| d.name == tool).unwrap_or_else(|| panic!("no tool {tool}"));
            let props = &d.schema["properties"];
            assert_eq!(props["checkpoint_every_s"]["type"], "number", "{tool}");
            assert_eq!(props["checkpoint_path"]["type"], "string", "{tool}");
            let required = d.schema["required"].as_array().cloned().unwrap_or_default();
            assert!(required.iter().all(|r| r != "checkpoint_every_s" && r != "checkpoint_path"), "{tool}: optional only");
        }
        let run = defs.iter().find(|d| d.name == "run_study").unwrap();
        assert_eq!(run.schema["properties"]["resume_from"]["type"], "string");
        // the arguments that were there stay
        for k in ["cases", "query", "max_channels", "timeout_s"] {
            assert!(run.schema["properties"].get(k).is_some(), "{k}");
        }
        // a call without them asks for no checkpoint, so the study takes the path it always took
        assert_eq!(opts_from_args(&json!({"cases": [0], "timeout_s": 30})).unwrap(), None);
    }

    #[test]
    fn a_partial_marker_is_a_result_section_and_a_finished_result_has_none() {
        let p = crate::model::Project::default();
        let mut r = crate::run::empty_result(&p, 0);
        assert!(r.partial_info().is_none() && r.sections.is_empty());
        r.set_partial(PartialInfo { t_done: 3.0, t_end: 10.0, reason: "timer".into(), written_at: "x".into() });
        let note = partial_note(&r).unwrap();
        assert!(note.contains("PARTIAL") && note.contains("3") && note.contains("10") && note.contains("timer"), "{note}");
        let json = serde_json::to_string(&r).unwrap();
        let back: CaseResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back.partial_info().unwrap().t_done, 3.0);
        r.clear_partial();
        assert!(!serde_json::to_string(&r).unwrap().contains("\"partial\""), "a finished result carries nothing");
    }

    #[test]
    fn writer_without_a_path_uses_the_default_folder_and_a_given_path_is_kept() {
        let o = Opts { every_s: 10.0, path: None };
        let w = Writer::start("run_study", &o).unwrap();
        assert!(w.path().starts_with(default_dir()) && w.is_owned());
        let p = std::env::temp_dir().join(format!("omp_ck_given_{}.ompr", std::process::id()));
        let w = Writer::start("run_study", &Opts { every_s: 10.0, path: Some(p.clone()) }).unwrap();
        assert!(!w.is_owned() && w.path() == p);
    }
}
