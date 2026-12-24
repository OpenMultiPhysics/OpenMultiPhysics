//! Local conformance run (`omp-cli conformance run`): one JSON file per machine that records, for a fixed set of
//! small checks, whether the numbers of this build on this machine meet the criterion of each check, together with the
//! capabilities report that explains which stack produced them.
//!
//! The checks are the open V&V benchmarks of the scorecard, the analytic or published values of the example library
//! (`omp_demos::expected`), the GPU helper self-tests and a short timing set. Every item has one of three outcomes:
//! "meets criterion", "does not meet criterion" or "skipped". Wall time is recorded for information only and is never
//! part of a criterion. The report carries the V&V / PE sign-off disclaimer of the scorecard and of `attest`.
//!
//! Profiles:
//! * `quick`: capabilities and scorecard (a few seconds).
//! * `package`: `quick` plus the GPU self-tests, the timing set and the expected-value table (minutes). It needs only
//!   what a release package holds: no source tree, no toolchain.
//!
//! Each model run is bounded to [`ITEM_LIMIT`] and the whole run to a budget (`--budget-min`); work that does not fit
//! is not started and is listed in `not_run`, so a missing section is never mistaken for a result.

use crate::capabilities::{Capabilities, Level, probe, utc_now_iso};
use crate::demos::expected::{Expected, Need, Series, Tol, expected};
use omp_core::run::{CaseResult, run_case};
use omp_core::scorecard::{BenchStatus, ScorecardOptions, run_scorecard};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Identifier of the result file format. Keys are only added, never renamed or removed.
pub const SCHEMA: &str = "omp-conformance-v1";
pub const SCHEMA_VERSION: u32 = 1;

/// Longest a single model run or helper process may take.
pub const ITEM_LIMIT: Duration = Duration::from_secs(300);

/// Examples of the timing set (small, from different solvers). `cfd_viv_2d` needs a compute device.
pub const TIMING_DEMOS: &[&str] =
    &["sph_gearbox_splash_3d", "gas_engine_i4_ecu", "vac_plate_cavity", "cfd_viv_2d", "el_sst_ev_dcfc"];

/// Time the scorecard and the GPU self-tests are expected to need at most; a section whose estimate does not fit into
/// the remaining budget is not started.
const SCORECARD_ESTIMATE: Duration = Duration::from_secs(30);
const GPU_ESTIMATE: Duration = Duration::from_secs(60);
const TIMING_ESTIMATE: Duration = Duration::from_secs(120);

/// Exit codes (the uniform table of the command line): all items met or skipped, at least one item does not meet its
/// criterion, usage error, a file could not be written.
pub const EXIT_DONE: i32 = 0;
pub const EXIT_NOT_MET: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_IO: i32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    #[serde(rename = "meets criterion")]
    Meets,
    #[serde(rename = "does not meet criterion")]
    DoesNotMeet,
    #[serde(rename = "skipped")]
    Skipped,
}

impl Outcome {
    pub fn label(self) -> &'static str {
        match self {
            Outcome::Meets => "meets criterion",
            Outcome::DoesNotMeet => "does not meet criterion",
            Outcome::Skipped => "skipped",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Quick,
    Package,
}

impl Profile {
    pub const ALL: [Profile; 2] = [Profile::Quick, Profile::Package];

    pub fn name(self) -> &'static str {
        match self {
            Profile::Quick => "quick",
            Profile::Package => "package",
        }
    }

    pub fn parse(s: &str) -> Option<Profile> {
        Self::ALL.into_iter().find(|p| p.name() == s)
    }

    pub fn default_budget_min(self) -> u64 {
        match self {
            Profile::Quick => 5,
            Profile::Package => 20,
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            Profile::Quick => "capabilities report and the open V&V scorecard",
            Profile::Package => {
                "quick, plus the GPU helper self-tests, a timing set and the expected values of the example library"
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub profile: Profile,
    /// Longest the whole run may take; sections and runs that do not fit are not started.
    pub budget: Duration,
    pub no_gpu: bool,
    pub no_timing: bool,
    /// Also run the expected-value entries marked as long running.
    pub slow: bool,
    /// Only expected values of examples whose id contains this text.
    pub only: Option<String>,
    pub note: String,
}

impl Options {
    pub fn new(profile: Profile) -> Self {
        Self {
            profile,
            budget: Duration::from_secs(profile.default_budget_min() * 60),
            no_gpu: false,
            no_timing: false,
            slow: false,
            only: None,
            note: String::new(),
        }
    }
}

// ---- result file ----

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunOptions {
    pub slow: bool,
    pub no_gpu: bool,
    pub no_timing: bool,
    pub only: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunInfo {
    /// `<utc time>-<machine slug>`, also the name of the result file.
    pub id: String,
    pub started_utc: String,
    pub finished_utc: String,
    pub wall_s: f64,
    pub profile: String,
    pub budget_s: u64,
    pub options: RunOptions,
    pub note: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts {
    pub meets: usize,
    pub does_not_meet: usize,
    pub skipped: usize,
}

impl Counts {
    fn add(&mut self, o: Outcome) {
        match o {
            Outcome::Meets => self.meets += 1,
            Outcome::DoesNotMeet => self.does_not_meet += 1,
            Outcome::Skipped => self.skipped += 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Summary {
    /// "does not meet criterion" when any item does not; "skipped" when nothing was evaluated; else "meets criterion".
    pub outcome: Outcome,
    #[serde(flatten)]
    pub total: Counts,
    pub sections: BTreeMap<String, Counts>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScorecardItem {
    pub id: String,
    pub domain: String,
    pub quantity: String,
    pub unit: String,
    pub measured: Option<f64>,
    pub reference: Option<f64>,
    pub rel_error_pct: Option<f64>,
    pub tol_pct: f64,
    pub outcome: Outcome,
    pub wall_s: f64,
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScorecardSection {
    pub omp_version: String,
    pub chrono_version: String,
    pub wall_s: f64,
    pub items: Vec<ScorecardItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TolInfo {
    /// "rel" or "abs"
    pub kind: String,
    pub value: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpectedItem {
    pub id: String,
    pub case: usize,
    pub comp: String,
    pub channel: String,
    pub stat: String,
    pub series: String,
    pub value: f64,
    pub got: Option<f64>,
    pub tol: TolInfo,
    pub need: String,
    /// The formula or reference the value comes from (text of the table).
    pub source: String,
    pub outcome: Outcome,
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpectedSection {
    pub wall_s: f64,
    pub checked: usize,
    pub skipped: usize,
    pub entries: Vec<ExpectedItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuCheck {
    pub name: String,
    pub outcome: Outcome,
    pub max_err: Option<f64>,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuPart {
    pub part: String,
    pub outcome: Outcome,
    pub checks: Vec<GpuCheck>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuSection {
    pub cmd: String,
    pub exit: Option<i32>,
    pub wall_s: f64,
    pub parts: Vec<GpuPart>,
    /// Why the helper did not run to the end (start failure, time-out); `None` when it did.
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimingItem {
    pub demo: String,
    pub case: usize,
    pub repeats: usize,
    /// Information only: the outcome says whether the run finished without error, never how fast it was.
    pub wall_s: f64,
    pub solver_s: Option<f64>,
    pub simulated_s: Option<f64>,
    /// Simulated time over wall time (transient studies).
    pub rtf: Option<f64>,
    /// Not measured in this version (a portable measurement needs platform calls).
    pub peak_rss_mb: Option<f64>,
    pub outcome: Outcome,
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NotRun {
    pub section: String,
    pub why: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub schema: String,
    pub schema_version: u32,
    /// [`omp_core::attest::DISCLAIMER`]
    pub disclaimer: String,
    pub run: RunInfo,
    pub summary: Summary,
    /// The redacted capabilities report (`omp-capabilities-v1`) of the machine.
    pub capabilities: Value,
    pub scorecard: Option<ScorecardSection>,
    pub gpu_selftest: Option<GpuSection>,
    pub timing: Option<Vec<TimingItem>>,
    pub expected_values: Option<ExpectedSection>,
    pub not_run: Vec<NotRun>,
}

impl Report {
    /// Exit code of the command line for this report.
    pub fn exit_code(&self) -> i32 {
        if self.summary.total.does_not_meet > 0 { EXIT_NOT_MET } else { EXIT_DONE }
    }

    fn outcomes(&self) -> Vec<(&'static str, Outcome)> {
        let mut v = Vec::new();
        if let Some(s) = &self.scorecard {
            v.extend(s.items.iter().map(|i| ("scorecard", i.outcome)));
        }
        if let Some(g) = &self.gpu_selftest {
            v.extend(g.parts.iter().map(|p| ("gpu_selftest", p.outcome)));
            if g.detail.is_some() {
                v.push(("gpu_selftest", Outcome::DoesNotMeet));
            }
        }
        if let Some(t) = &self.timing {
            v.extend(t.iter().map(|i| ("timing", i.outcome)));
        }
        if let Some(e) = &self.expected_values {
            v.extend(e.entries.iter().map(|i| ("expected_values", i.outcome)));
        }
        v
    }
}

fn summarize(report: &Report) -> Summary {
    let mut total = Counts::default();
    let mut sections: BTreeMap<String, Counts> = BTreeMap::new();
    for (section, o) in report.outcomes() {
        total.add(o);
        sections.entry(section.to_string()).or_default().add(o);
    }
    let outcome = if total.does_not_meet > 0 {
        Outcome::DoesNotMeet
    } else if total.meets == 0 {
        Outcome::Skipped
    } else {
        Outcome::Meets
    };
    Summary { outcome, total, sections }
}

// ---- run ----

struct Budget {
    start: Instant,
    limit: Duration,
}

impl Budget {
    fn remaining(&self) -> Duration {
        self.limit.saturating_sub(self.start.elapsed())
    }
}

/// A case run with its wall time.
struct Bounded {
    result: CaseResult,
    wall_s: f64,
    /// Stopped because `limit` ran out.
    stopped: bool,
}

/// Runs one case and stops it (the solver keeps the steps computed so far, or reports an error) when `limit` has passed.
fn run_bounded(p: &crate::model::Project, case: usize, limit: Duration) -> Bounded {
    let cancel = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let watch = {
        let (cancel, done) = (cancel.clone(), done.clone());
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while !done.load(Ordering::Relaxed) {
                if t0.elapsed() >= limit {
                    cancel.store(true, Ordering::Relaxed);
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        })
    };
    let t0 = Instant::now();
    let result = run_case(p, case, &cancel, &mut |_| {});
    let wall_s = t0.elapsed().as_secs_f64();
    done.store(true, Ordering::Relaxed);
    let _ = watch.join();
    Bounded { result, wall_s, stopped: cancel.load(Ordering::Relaxed) }
}

/// First non-finite sample of a result, as a sentence.
fn non_finite(r: &CaseResult) -> Option<String> {
    if r.time.iter().any(|t| !t.is_finite()) {
        return Some("non-finite time sample".to_string());
    }
    for (ch, series) in r.channels.iter().zip(&r.data) {
        if series.iter().any(|v| !v.is_finite()) {
            return Some(format!("non-finite value in channel '{} | {}'", ch.comp, ch.name));
        }
    }
    r.metrics
        .iter()
        .find(|(_, _, v, _)| !v.is_finite())
        .map(|(comp, name, v, _)| format!("non-finite metric '{comp} | {name}' = {v}"))
}

/// Lower case, ASCII letters and digits, other runs replaced by one dash.
pub fn slugify(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// `os-arch-cpu[-gpu]` of the machine, from the capabilities report; never the host name.
pub fn machine_slug(caps: &Capabilities) -> String {
    let mut s = format!("{}-{}", slugify(&caps.host.os), slugify(&caps.host.arch));
    let cpu = caps.host.cpu_brand.as_deref().map(slugify).unwrap_or_default();
    if !cpu.is_empty() {
        s.push('-');
        s.push_str(&cpu);
    }
    let gpu = caps
        .group("gpu_render")
        .and_then(|g| g.entries.iter().find(|e| e.selected))
        .and_then(|e| e.version.as_deref())
        .map(slugify)
        .unwrap_or_default();
    if !gpu.is_empty() && !cpu.contains(&gpu) {
        s.push('-');
        s.push_str(&gpu);
    }
    s
}

/// `2026-12-23T07:39:00Z` -> `20261223T073900Z`.
fn compact_utc(iso: &str) -> String {
    iso.chars().filter(|c| !matches!(c, '-' | ':')).collect()
}

fn scorecard_section(progress: &mut dyn FnMut(&str)) -> ScorecardSection {
    let opts = ScorecardOptions { domains: Vec::new(), timeout_s: 60.0 };
    let rep = run_scorecard(&opts, |o| progress(&format!("scorecard {}: {}", o.id, o.status.label())));
    let items = rep
        .outcomes
        .into_iter()
        .map(|o| ScorecardItem {
            outcome: match o.status {
                BenchStatus::Pass => Outcome::Meets,
                BenchStatus::Skipped => Outcome::Skipped,
                BenchStatus::Fail | BenchStatus::Error | BenchStatus::Timeout => Outcome::DoesNotMeet,
            },
            id: o.id,
            domain: o.domain,
            quantity: o.quantity,
            unit: o.unit,
            measured: o.measured,
            reference: o.reference,
            rel_error_pct: o.rel_error_pct,
            tol_pct: o.tol_pct,
            wall_s: o.wall_time_s,
            detail: o.detail,
        })
        .collect();
    ScorecardSection {
        omp_version: rep.omp_version,
        chrono_version: rep.chrono_version,
        wall_s: rep.total_wall_time_s,
        items,
    }
}

// ---- GPU helper self-tests ----

/// Parses the output of `omp-gpu --selftest`: `=== omp-gpu --selftest [n/3: part] ===` opens a part, `[PASS]`, `[FAIL]`
/// and `[SKIP]` lines are its checks, and `omp-gpu --selftest [part] OK` / `FAILED` closes it. A part without a closing
/// line (the helper crashed) does not meet its criterion.
pub fn parse_selftest(text: &str) -> Vec<GpuPart> {
    let mut parts: Vec<GpuPart> = Vec::new();
    let mut closed: BTreeSet<String> = BTreeSet::new();
    let mut failed: BTreeSet<String> = BTreeSet::new();
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("=== omp-gpu --selftest [") {
            let part = rest.split(']').next().unwrap_or("").rsplit(':').next().unwrap_or("").trim().to_string();
            parts.push(GpuPart { part, outcome: Outcome::DoesNotMeet, checks: Vec::new() });
        } else if let Some(rest) = line.strip_prefix("omp-gpu --selftest [") {
            let part = rest.split(']').next().unwrap_or("").to_string();
            let tail = rest.split(']').nth(1).unwrap_or("").trim();
            if tail.starts_with("OK") {
                closed.insert(part);
            } else if tail.starts_with("FAILED") {
                closed.insert(part.clone());
                failed.insert(part);
            }
        } else if let Some(cur) = parts.last_mut() {
            let (outcome, body) = if let Some(b) = line.strip_prefix("[PASS]") {
                (Outcome::Meets, b)
            } else if let Some(b) = line.strip_prefix("[FAIL]") {
                (Outcome::DoesNotMeet, b)
            } else if let Some(b) = line.strip_prefix("[SKIP]") {
                (Outcome::Skipped, b)
            } else {
                continue;
            };
            let body = body.trim();
            let (name, detail) = match body.split_once(": ") {
                Some((n, d)) => (n.trim().to_string(), d.trim().to_string()),
                None => (body.to_string(), String::new()),
            };
            let max_err = detail
                .split("max_err=")
                .nth(1)
                .and_then(|t| t.split(|c: char| c == ',' || c.is_whitespace()).next())
                .and_then(|t| t.parse::<f64>().ok());
            cur.checks.push(GpuCheck { name, outcome, max_err, detail });
        }
    }
    for p in &mut parts {
        let any_fail = p.checks.iter().any(|c| c.outcome == Outcome::DoesNotMeet);
        p.outcome = if failed.contains(&p.part) || any_fail || !closed.contains(&p.part) {
            Outcome::DoesNotMeet
        } else {
            Outcome::Meets
        };
    }
    parts
}

/// Runs a helper and collects its output; kills it after `limit`. Returns (exit code, stdout, stderr).
fn run_helper(path: &Path, args: &[&str], limit: Duration) -> Result<(Option<i32>, String, String), String> {
    let mut cmd = Command::new(path);
    cmd.args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(crate::platform::CREATE_NO_WINDOW);
    }
    let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", path.display()))?;
    let drain = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut s = String::new();
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            s.push_str(&String::from_utf8_lossy(&buf));
            s
        })
    };
    let out = child.stdout.take().map(|r| drain(Box::new(r)));
    let err = child.stderr.take().map(|r| drain(Box::new(r)));
    let t0 = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) if t0.elapsed() >= limit => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(format!("waiting for {}: {e}", path.display())),
        }
    };
    let stdout = out.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = err.and_then(|h| h.join().ok()).unwrap_or_default();
    match status {
        Some(st) => Ok((st.code(), stdout, stderr)),
        None => Err(format!("timed out after {} s", limit.as_secs())),
    }
}

/// Why the GPU self-tests cannot run on this machine, or the helper to run.
fn gpu_helper(caps: &Capabilities) -> Result<std::path::PathBuf, String> {
    let Some(path) = crate::cfd::helper::locate_gpu() else {
        return Err("the omp-gpu helper is not installed".to_string());
    };
    let has_adapter = caps.group("gpu_render").is_some_and(|g| g.entries.iter().any(|e| e.available));
    if !has_adapter {
        return Err("the capabilities report lists no graphics adapter".to_string());
    }
    Ok(path)
}

fn gpu_section(path: &Path, budget: &Budget) -> GpuSection {
    let t0 = Instant::now();
    let limit = ITEM_LIMIT.min(budget.remaining());
    let cmd = "omp-gpu --selftest".to_string();
    match run_helper(path, &["--selftest"], limit) {
        Ok((exit, stdout, stderr)) => {
            let mut text = stdout;
            text.push('\n');
            text.push_str(&stderr);
            GpuSection {
                cmd,
                exit,
                wall_s: t0.elapsed().as_secs_f64(),
                parts: parse_selftest(&text),
                detail: None,
            }
        }
        Err(why) => GpuSection { cmd, exit: None, wall_s: t0.elapsed().as_secs_f64(), parts: Vec::new(), detail: Some(why) },
    }
}

// ---- timing ----

/// Whether the CFD helper and a compute device are present (software devices count).
fn lbm_gate() -> Result<(), String> {
    if crate::cfd::helper::locate_lbm().is_none() {
        return Err("the omp-lbm helper is not installed".to_string());
    }
    match crate::cfd::helper::devices() {
        Ok(d) if d.is_empty() => Err("no compute device found".to_string()),
        Ok(_) => Ok(()),
        Err(e) => Err(format!("no compute device: {e}")),
    }
}

fn timing_section(budget: &Budget, progress: &mut dyn FnMut(&str)) -> Vec<TimingItem> {
    let registry = crate::demos::demos();
    let lbm = lbm_gate();
    let mut out = Vec::new();
    for id in TIMING_DEMOS {
        let skip = |detail: String| TimingItem {
            demo: id.to_string(),
            case: 0,
            repeats: 1,
            wall_s: 0.0,
            solver_s: None,
            simulated_s: None,
            rtf: None,
            peak_rss_mb: None,
            outcome: Outcome::Skipped,
            detail: Some(detail),
        };
        let Some(d) = registry.iter().find(|d| d.id == *id) else {
            out.push(TimingItem { outcome: Outcome::DoesNotMeet, ..skip("no example with this id".to_string()) });
            continue;
        };
        if *id == "cfd_viv_2d"
            && let Err(why) = &lbm
        {
            out.push(skip(why.clone()));
            continue;
        }
        let remaining = budget.remaining();
        if remaining < Duration::from_secs(5) {
            out.push(skip("budget exhausted".to_string()));
            continue;
        }
        progress(&format!("timing {id}"));
        let p = (d.build)();
        let b = run_bounded(&p, 0, ITEM_LIMIT.min(remaining));
        let budget_cut = b.stopped && remaining < ITEM_LIMIT;
        let (outcome, detail) = match (&b.result.error, b.stopped) {
            (_, true) if budget_cut => (Outcome::Skipped, Some("budget exhausted during the run".to_string())),
            (_, true) => (Outcome::DoesNotMeet, Some(format!("stopped after {} s", ITEM_LIMIT.as_secs()))),
            (Some(e), false) => (Outcome::DoesNotMeet, Some(format!("run failed: {e}"))),
            (None, false) => (Outcome::Meets, None),
        };
        let rtf = b.result.simulated_time.filter(|_| b.wall_s > 0.0).map(|t| t / b.wall_s);
        out.push(TimingItem {
            demo: id.to_string(),
            case: 0,
            repeats: 1,
            wall_s: b.wall_s,
            solver_s: b.result.solver_wall_time,
            simulated_s: b.result.simulated_time,
            rtf,
            peak_rss_mb: None,
            outcome,
            detail,
        });
    }
    out
}

// ---- expected values ----

fn need_label(n: Need) -> &'static str {
    match n {
        Need::None => "none",
        Need::Cantera => "cantera",
        Need::Lbm => "lbm",
        Need::Slow => "slow",
    }
}

fn series_label(s: Series) -> &'static str {
    match s {
        Series::Channel => "channel",
        Series::Curve => "curve",
        Series::Spectrum => "spectrum",
    }
}

fn expected_item(e: &Expected, got: Option<f64>, outcome: Outcome, detail: Option<String>) -> ExpectedItem {
    let (kind, value) = match e.tol {
        Tol::Rel(r) => ("rel", r),
        Tol::Abs(a) => ("abs", a),
    };
    ExpectedItem {
        id: e.id.to_string(),
        case: e.case,
        comp: e.comp.to_string(),
        channel: e.channel.to_string(),
        stat: format!("{:?}", e.stat),
        series: series_label(e.series).to_string(),
        value: e.value,
        got,
        tol: TolInfo { kind: kind.to_string(), value },
        need: need_label(e.need).to_string(),
        source: e.source.to_string(),
        outcome,
        detail,
    }
}

fn expected_section(
    opts: &Options,
    cantera: bool,
    budget: &Budget,
    progress: &mut dyn FnMut(&str),
) -> ExpectedSection {
    let t0 = Instant::now();
    let mut by_id: BTreeMap<&'static str, Vec<Expected>> = BTreeMap::new();
    for e in expected() {
        if opts.only.as_deref().is_some_and(|o| !e.id.contains(o)) {
            continue;
        }
        by_id.entry(e.id).or_default().push(e);
    }
    let registry = crate::demos::demos();
    let mut lbm: Option<Result<(), String>> = None;
    let mut entries: Vec<ExpectedItem> = Vec::new();
    let n_ids = by_id.len();
    for (k, (id, raw)) in by_id.iter().enumerate() {
        let skip_all = |why: &str, entries: &mut Vec<ExpectedItem>, list: &[&Expected]| {
            for e in list {
                entries.push(expected_item(e, None, Outcome::Skipped, Some(why.to_string())));
            }
        };
        let mut active: Vec<&Expected> = Vec::new();
        for e in raw {
            let why = match e.need {
                Need::None => None,
                Need::Cantera => (!cantera).then(|| "Cantera is not available".to_string()),
                Need::Lbm => lbm.get_or_insert_with(lbm_gate).clone().err(),
                Need::Slow => (!opts.slow).then(|| "long-running example (use --slow)".to_string()),
            };
            match why {
                Some(w) => entries.push(expected_item(e, None, Outcome::Skipped, Some(w))),
                None => active.push(e),
            }
        }
        if active.is_empty() {
            continue;
        }
        let Some(d) = registry.iter().find(|d| d.id == *id) else {
            for e in &active {
                let why = "no example with this id (renamed or removed?)".to_string();
                entries.push(expected_item(e, None, Outcome::DoesNotMeet, Some(why)));
            }
            continue;
        };
        if budget.remaining() < Duration::from_secs(5) {
            skip_all("budget exhausted", &mut entries, &active);
            continue;
        }
        progress(&format!("expected values [{}/{}] {id}", k + 1, n_ids));
        let p = (d.build)();
        let n_cases = p.cases.cases.len().max(1);
        let needed: BTreeSet<usize> = active.iter().flat_map(|e| e.referenced_cases()).collect();
        let mut results: BTreeMap<usize, CaseResult> = BTreeMap::new();
        // why a case has no usable result: (outcome of the entries that read it, reason)
        let mut failed_cases: BTreeMap<usize, (Outcome, String)> = BTreeMap::new();
        for case in needed {
            if case >= n_cases {
                failed_cases.insert(case, (Outcome::DoesNotMeet, format!("case {case} does not exist ({n_cases} cases)")));
                continue;
            }
            let remaining = budget.remaining();
            if remaining < Duration::from_secs(5) {
                failed_cases.insert(case, (Outcome::Skipped, "budget exhausted".to_string()));
                continue;
            }
            let b = run_bounded(&p, case, ITEM_LIMIT.min(remaining));
            if b.stopped {
                let cut = remaining < ITEM_LIMIT;
                failed_cases.insert(
                    case,
                    if cut {
                        (Outcome::Skipped, "budget exhausted during the run".to_string())
                    } else {
                        (Outcome::DoesNotMeet, format!("run stopped after {} s", ITEM_LIMIT.as_secs()))
                    },
                );
            } else if let Some(err) = &b.result.error {
                failed_cases.insert(case, (Outcome::DoesNotMeet, format!("run failed: {err}")));
            } else if let Some(why) = non_finite(&b.result) {
                failed_cases.insert(case, (Outcome::DoesNotMeet, why));
            } else {
                results.insert(case, b.result);
            }
        }
        for e in active {
            if let Some((o, why)) = e.referenced_cases().iter().find_map(|c| failed_cases.get(c)) {
                entries.push(expected_item(e, None, *o, Some(why.clone())));
                continue;
            }
            match e.evaluate_cases(&results) {
                Err(why) => entries.push(expected_item(e, None, Outcome::DoesNotMeet, Some(why))),
                Ok(got) => {
                    let meets = e.tol.accepts(got, e.value);
                    let o = if meets { Outcome::Meets } else { Outcome::DoesNotMeet };
                    entries.push(expected_item(e, Some(got), o, None));
                }
            }
        }
    }
    let skipped = entries.iter().filter(|e| e.outcome == Outcome::Skipped).count();
    ExpectedSection {
        wall_s: t0.elapsed().as_secs_f64(),
        checked: entries.len() - skipped,
        skipped,
        entries,
    }
}

/// Runs the profile of `opts`. `progress` receives one line per item that is about to run.
pub fn run(opts: &Options, progress: &mut dyn FnMut(&str)) -> Report {
    let started = utc_now_iso();
    let budget = Budget { start: Instant::now(), limit: opts.budget };
    let mut not_run: Vec<NotRun> = Vec::new();
    let mut skip_section = |section: &str, why: &str| {
        not_run.push(NotRun { section: section.to_string(), why: why.to_string() });
    };

    progress("capabilities");
    let caps = probe(Level::Default);
    let capabilities = caps.to_value(true);
    let package = opts.profile == Profile::Package;

    let scorecard = if budget.remaining() >= SCORECARD_ESTIMATE {
        Some(scorecard_section(progress))
    } else {
        skip_section("scorecard", "budget");
        None
    };

    let gpu_selftest = if !package {
        skip_section("gpu_selftest", "profile quick");
        None
    } else if opts.no_gpu {
        skip_section("gpu_selftest", "--no-gpu");
        None
    } else if budget.remaining() < GPU_ESTIMATE {
        skip_section("gpu_selftest", "budget");
        None
    } else {
        match gpu_helper(&caps) {
            Ok(path) => {
                progress("gpu self-tests");
                Some(gpu_section(&path, &budget))
            }
            Err(why) => {
                skip_section("gpu_selftest", &why);
                None
            }
        }
    };

    let timing = if !package {
        skip_section("timing", "profile quick");
        None
    } else if opts.no_timing {
        skip_section("timing", "--no-timing");
        None
    } else if budget.remaining() < TIMING_ESTIMATE {
        skip_section("timing", "budget");
        None
    } else {
        Some(timing_section(&budget, progress))
    };

    let expected_values = if !package {
        skip_section("expected_values", "profile quick");
        None
    } else if budget.remaining() < Duration::from_secs(10) {
        skip_section("expected_values", "budget");
        None
    } else {
        let cantera = omp_core::gas::cantera::available();
        Some(expected_section(opts, cantera, &budget, progress))
    };

    let wall_s = budget.start.elapsed().as_secs_f64();
    let finished = utc_now_iso();
    let mut report = Report {
        schema: SCHEMA.to_string(),
        schema_version: SCHEMA_VERSION,
        disclaimer: omp_core::attest::DISCLAIMER.to_string(),
        run: RunInfo {
            id: format!("{}-{}", compact_utc(&started), machine_slug(&caps)),
            started_utc: started,
            finished_utc: finished,
            wall_s,
            profile: opts.profile.name().to_string(),
            budget_s: opts.budget.as_secs(),
            options: RunOptions {
                slow: opts.slow,
                no_gpu: opts.no_gpu,
                no_timing: opts.no_timing,
                only: opts.only.clone(),
            },
            note: opts.note.clone(),
        },
        summary: Summary { outcome: Outcome::Skipped, total: Counts::default(), sections: BTreeMap::new() },
        capabilities,
        scorecard,
        gpu_selftest,
        timing,
        expected_values,
        not_run,
    };
    report.summary = summarize(&report);
    report
}

// ---- text summary ----

/// Compact text of a report: counts per section, the items that do not meet their criterion, the sections not run.
pub fn format_summary(r: &Report) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "Conformance run {} (profile {}, {:.1} s)", r.run.id, r.run.profile, r.run.wall_s);
    let _ = writeln!(s, "{:<18} {:>6} {:>8} {:>8}", "section", "meets", "does not", "skipped");
    for (name, c) in &r.summary.sections {
        let _ = writeln!(s, "{:<18} {:>6} {:>8} {:>8}", name, c.meets, c.does_not_meet, c.skipped);
    }
    let t = &r.summary.total;
    let _ = writeln!(s, "{:<18} {:>6} {:>8} {:>8}", "total", t.meets, t.does_not_meet, t.skipped);
    let mut misses: Vec<String> = Vec::new();
    if let Some(sc) = &r.scorecard {
        for i in sc.items.iter().filter(|i| i.outcome == Outcome::DoesNotMeet) {
            misses.push(format!("scorecard {}: {}", i.id, i.detail.as_deref().unwrap_or("outside tolerance")));
        }
    }
    if let Some(g) = &r.gpu_selftest {
        if let Some(d) = &g.detail {
            misses.push(format!("gpu_selftest: {d}"));
        }
        for p in g.parts.iter().filter(|p| p.outcome == Outcome::DoesNotMeet) {
            misses.push(format!("gpu_selftest {}", p.part));
        }
    }
    if let Some(t) = &r.timing {
        for i in t.iter().filter(|i| i.outcome == Outcome::DoesNotMeet) {
            misses.push(format!("timing {}: {}", i.demo, i.detail.as_deref().unwrap_or("run did not finish")));
        }
    }
    if let Some(e) = &r.expected_values {
        for i in e.entries.iter().filter(|i| i.outcome == Outcome::DoesNotMeet) {
            let how = match (i.got, &i.detail) {
                (Some(g), _) => format!("got {g:.6e}, expected {:.6e}", i.value),
                (None, Some(d)) => d.clone(),
                _ => String::new(),
            };
            misses.push(format!("expected {}[{}] {}:{}: {how}", i.id, i.case, i.comp, i.channel));
        }
    }
    if !misses.is_empty() {
        let _ = writeln!(s, "\nDoes not meet criterion ({}):", misses.len());
        for m in misses.iter().take(40) {
            let _ = writeln!(s, "  {m}");
        }
        if misses.len() > 40 {
            let _ = writeln!(s, "  ... and {} more (see the result file)", misses.len() - 40);
        }
    }
    if !r.not_run.is_empty() {
        let _ = writeln!(s, "\nNot run:");
        for n in &r.not_run {
            let _ = writeln!(s, "  {}: {}", n.section, n.why);
        }
    }
    let _ = writeln!(s, "\nOverall: {}", r.summary.outcome.label());
    let _ = writeln!(s, "Wall times are information only and are not part of any criterion.");
    let _ = writeln!(s, "{}", r.disclaimer);
    s
}

// ---- command line ----

const USAGE: &str = "usage: omp-cli conformance run [--profile quick|package] [--out <file>|-] [--budget-min N] [--no-gpu] [--no-timing] [--slow] [--only <text>] [--note <text>]\n       omp-cli conformance profiles";

/// `omp-cli conformance <run|profiles> ...` (`args` are the arguments after `conformance`). Returns the exit code:
/// 0 done and no item fails its criterion, 1 at least one item does not meet its criterion, 2 usage, 3 a file could
/// not be written.
pub fn run_cli(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("profiles") => {
            for p in Profile::ALL {
                println!("{:<8} {} (default budget {} min)", p.name(), p.describe(), p.default_budget_min());
            }
            EXIT_DONE
        }
        Some("run") => run_command(&args[1..]),
        _ => {
            eprintln!("{USAGE}");
            EXIT_USAGE
        }
    }
}

fn run_command(args: &[String]) -> i32 {
    let usage = |msg: &str| {
        eprintln!("error: {msg}\n{USAGE}");
        EXIT_USAGE
    };
    let mut profile = Profile::Package;
    let mut budget_min: Option<u64> = None;
    let (mut out, mut only, mut note) = (None::<String>, None::<String>, String::new());
    let (mut no_gpu, mut no_timing, mut slow) = (false, false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--profile" => match value("--profile") {
                Ok(v) => match Profile::parse(&v) {
                    Some(p) => profile = p,
                    None => return usage(&format!("unknown profile '{v}' (quick or package)")),
                },
                Err(e) => return usage(&e),
            },
            "--budget-min" => match value("--budget-min").and_then(|v| {
                v.parse::<u64>().map_err(|_| format!("--budget-min expects a whole number of minutes, got '{v}'"))
            }) {
                Ok(v) => budget_min = Some(v),
                Err(e) => return usage(&e),
            },
            "--out" => match value("--out") {
                Ok(v) => out = Some(v),
                Err(e) => return usage(&e),
            },
            "--only" => match value("--only") {
                Ok(v) => only = Some(v),
                Err(e) => return usage(&e),
            },
            "--note" => match value("--note") {
                Ok(v) => note = v,
                Err(e) => return usage(&e),
            },
            "--no-gpu" => no_gpu = true,
            "--no-timing" => no_timing = true,
            "--slow" => slow = true,
            other => return usage(&format!("unknown argument '{other}'")),
        }
    }
    let mut opts = Options::new(profile);
    if let Some(m) = budget_min {
        opts.budget = Duration::from_secs(m * 60);
    }
    opts.no_gpu = no_gpu;
    opts.no_timing = no_timing;
    opts.slow = slow;
    opts.only = only;
    opts.note = note;

    let report = run(&opts, &mut |line| eprintln!("  {line}"));
    let json = match serde_json::to_string_pretty(&report) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("error: cannot serialize the report: {e}");
            return EXIT_IO;
        }
    };
    let to_stdout = out.as_deref() == Some("-");
    let summary = format_summary(&report);
    if to_stdout {
        println!("{json}");
        eprint!("{summary}");
    } else {
        let path = out.unwrap_or_else(|| format!("conformance-{}.json", report.run.id));
        let write = || -> std::io::Result<()> {
            if let Some(dir) = Path::new(&path).parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(&path, &json)
        };
        if let Err(e) = write() {
            eprintln!("error: cannot write {path}: {e}");
            return EXIT_IO;
        }
        print!("{summary}");
        println!("Result file: {path}");
    }
    report.exit_code()
}
