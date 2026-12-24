//! Opt-in verification, validation, and resource telemetry (`omp-website-telemetry-v1`).
//!
//! Collects structured accuracy comparisons, problem sizes, wall/CPU timings, peak memory,
//! and optional GPU telemetry for V&V benchmarks and test runs. All verdicts use neutral
//! `"meets"` / `"outside"` / `"skipped"` / `"error"` wording and every report is stamped
//! with [`crate::attest::DISCLAIMER`].
//!
//! Collection is completely disabled with zero I/O overhead unless the environment variable
//! `OMP_TELEMETRY_SHARD_DIR` is set to a writable directory, in which case each thread
//! appends JSONL records to its own shard file (`shard_<pid>_<tid>.jsonl`) without lock
//! contention across parallel tests.

use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Schema identifier written to every [`TelemetryReport`] and shard record.
pub const SCHEMA_VERSION: &str = "omp-website-telemetry-v1";

/// Environment variable activating opt-in per-thread JSONL telemetry shard output.
pub const SHARD_DIR_ENV: &str = "OMP_TELEMETRY_SHARD_DIR";

/// Optional environment variable naming the active test suite / binary for shard correlation.
pub const SUITE_ENV: &str = "OMP_TELEMETRY_SUITE";

/// Neutral benchmark verdict constants (never regulatory PASS/FAIL labels).
pub const VERDICT_MEETS: &str = "meets";
pub const VERDICT_OUTSIDE: &str = "outside";
pub const VERDICT_SKIPPED: &str = "skipped";
pub const VERDICT_ERROR: &str = "error";

/// Neutral evidence category constants.
pub const CATEGORY_VALIDATION: &str = "validation";
pub const CATEGORY_CROSS_SOLVER: &str = "cross_solver_agreement";
pub const CATEGORY_STRUCTURAL: &str = "structural_check";

/// Top-level `omp-website-telemetry-v1` report document.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetryReport {
    pub schema: String,
    pub disclaimer: String,
    pub provenance: ProvenanceInfo,
    pub environment: EnvironmentInfo,
    pub summary: TelemetrySummary,
    pub records: Vec<TestTelemetryRecord>,
}

/// Build and run provenance metadata.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProvenanceInfo {
    pub omp_version: String,
    pub chrono_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    pub source: String,
    pub timestamp_utc_epoch_s: u64,
}

/// Host hardware and OS metadata.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentInfo {
    pub os: String,
    pub arch: String,
    pub cpu_threads: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_devices: Vec<GpuDeviceInfo>,
}

/// Description of one visible GPU / compute device.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_bytes: Option<u64>,
}

/// Aggregate counters across all records in a [`TelemetryReport`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub total: usize,
    pub meets: usize,
    pub outside: usize,
    pub skipped: usize,
    pub error: usize,
    pub total_wall_time_s: f64,
}

/// One benchmark, test, or `run_case` telemetry entry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TestTelemetryRecord {
    pub id: String,
    pub domain: String,
    /// `"validation"`, `"cross_solver_agreement"`, or `"structural_check"`.
    pub category: String,
    pub title: String,
    #[serde(default)]
    pub description: String,
    /// `"meets"`, `"outside"`, `"skipped"`, or `"error"`.
    pub verdict: String,
    pub problem_size: ProblemSize,
    pub timing: TimingMetrics,
    pub resources: ResourceMetrics,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<GpuMetrics>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comparisons: Vec<ComparisonRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Discretization and output sizes for a simulated model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProblemSize {
    pub bodies: usize,
    pub nodes: usize,
    pub elements: usize,
    pub dofs: usize,
    pub channels: usize,
    pub samples: usize,
    pub frames: usize,
}

/// Execution and CPU timing breakdown [s].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TimingMetrics {
    pub wall_time_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_wall_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_user_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_system_s: Option<f64>,
}

/// Host memory and thread usage snapshot.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResourceMetrics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_rss_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rss_delta_bytes: Option<i64>,
    pub threads: usize,
}

/// Optional GPU compute metrics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuMetrics {
    pub used: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_vram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_time_s: Option<f64>,
}

/// One numeric comparison against an analytic, conservation, or public reference value.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ComparisonRecord {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
    pub unit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abs_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rel_error: Option<f64>,
    pub tolerance: ToleranceSpec,
    /// `"meets"` or `"outside"`.
    pub verdict: String,
}

/// Acceptance tolerance specification for a [`ComparisonRecord`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ToleranceSpec {
    /// `"abs"`, `"rel"`, or `"pct"`.
    pub kind: String,
    pub value: f64,
    pub unit: String,
}

/// Point-in-time process resource sample (zero external crates).
#[derive(Clone, Copy, Debug, Default)]
pub struct ResourceSnapshot {
    pub user_s: f64,
    pub sys_s: f64,
    pub peak_rss_bytes: u64,
}

/// Samples current process CPU time and peak resident set size.
#[cfg(unix)]
pub fn sample_resources() -> ResourceSnapshot {
    // SAFETY: `libc::rusage` is a plain C struct; zero-initialization is valid before `getrusage`.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid, exclusively borrowed local out-parameter for `RUSAGE_SELF`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return ResourceSnapshot::default();
    }
    let user_s = usage.ru_utime.tv_sec as f64 + usage.ru_utime.tv_usec as f64 * 1e-6;
    let sys_s = usage.ru_stime.tv_sec as f64 + usage.ru_stime.tv_usec as f64 * 1e-6;

    // macOS reports `ru_maxrss` in bytes; Linux/BSD report KiB.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    let peak_rss_bytes = usage.ru_maxrss.max(0) as u64;
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    let mut peak_rss_bytes = usage.ru_maxrss.max(0) as u64 * 1024;

    #[cfg(target_os = "linux")]
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    peak_rss_bytes = peak_rss_bytes.max(kb * 1024);
                }
                break;
            }
        }
    }

    ResourceSnapshot { user_s, sys_s, peak_rss_bytes }
}

/// Samples current process CPU time and peak working-set memory on Windows without extra crates.
#[cfg(windows)]
pub fn sample_resources() -> ResourceSnapshot {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    // SAFETY: kernel32 ABI signatures match Windows SDK definitions for these process query APIs.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn GetProcessTimes(
            process: *mut core::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let ft_to_s = |ft: &FileTime| -> f64 {
        let ticks = ((ft.high as u64) << 32) | (ft.low as u64);
        ticks as f64 * 1e-7
    };
    // SAFETY: `GetCurrentProcess` returns a pseudo-handle; all out-pointers reference initialized locals with exact `cb` size.
    unsafe {
        let proc = GetCurrentProcess();
        let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
        let (user_s, sys_s) = if GetProcessTimes(proc, &mut c, &mut e, &mut k, &mut u) != 0 {
            (ft_to_s(&u), ft_to_s(&k))
        } else {
            (0.0, 0.0)
        };
        let mut pmc = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        let peak_rss_bytes = if K32GetProcessMemoryInfo(proc, &mut pmc, pmc.cb) != 0 {
            pmc.peak_working_set_size as u64
        } else {
            0
        };
        ResourceSnapshot { user_s, sys_s, peak_rss_bytes }
    }
}

#[cfg(not(any(unix, windows)))]
pub fn sample_resources() -> ResourceSnapshot {
    ResourceSnapshot::default()
}

/// Returns the current host environment summary.
pub fn current_environment() -> EnvironmentInfo {
    let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    EnvironmentInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_threads,
        gpu_devices: Vec::new(),
    }
}

/// Returns the current UTC Unix timestamp in seconds.
pub fn now_epoch_s() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Builds a [`TelemetrySummary`] from a list of records.
pub fn summarize(records: &[TestTelemetryRecord]) -> TelemetrySummary {
    let mut s = TelemetrySummary { total: records.len(), ..Default::default() };
    for r in records {
        match r.verdict.as_str() {
            VERDICT_MEETS => s.meets += 1,
            VERDICT_OUTSIDE => s.outside += 1,
            VERDICT_SKIPPED => s.skipped += 1,
            _ => s.error += 1,
        }
        if r.timing.wall_time_s.is_finite() {
            s.total_wall_time_s += r.timing.wall_time_s;
        }
    }
    s
}

/// Writes a [`TelemetryReport`] as pretty JSON (creating parent directories when needed).
pub fn write_report_json(path: &Path, report: &TelemetryReport) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(report).map_err(|e| format!("cannot serialize telemetry: {e}"))?;
    fs::write(path, json).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

// -------------------------------------------------------------------------------------------------
// Opt-in thread-local JSONL shard writer (zero overhead when OMP_TELEMETRY_SHARD_DIR is unset)
// -------------------------------------------------------------------------------------------------

static SHARD_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
static SUITE_NAME: OnceLock<Option<String>> = OnceLock::new();
static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);

fn current_suite() -> Option<&'static str> {
    SUITE_NAME
        .get_or_init(|| {
            let val = std::env::var(SUITE_ENV).ok()?;
            let trimmed = val.trim();
            if trimmed.is_empty() { None } else { Some(trimmed.to_string()) }
        })
        .as_deref()
}

fn shard_dir() -> Option<&'static Path> {
    SHARD_DIR
        .get_or_init(|| {
            let val = std::env::var(SHARD_DIR_ENV).ok()?;
            let trimmed = val.trim();
            if trimmed.is_empty() {
                None
            } else {
                let p = PathBuf::from(trimmed);
                let _ = fs::create_dir_all(&p);
                Some(p)
            }
        })
        .as_deref()
}

/// True when `OMP_TELEMETRY_SHARD_DIR` is set to a non-empty directory.
#[inline]
pub fn active() -> bool {
    shard_dir().is_some()
}

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum ShardEvent<'a> {
    Run {
        schema: &'static str,
        timestamp_utc_epoch_s: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        suite: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        thread: Option<&'a str>,
        model: &'a str,
        case_idx: usize,
        ok: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<&'a str>,
        problem_size: &'a ProblemSize,
        timing: &'a TimingMetrics,
        resources: &'a ResourceMetrics,
        #[serde(skip_serializing_if = "Option::is_none")]
        gpu: Option<&'a GpuMetrics>,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<&'a str>,
    },
    Comparison {
        schema: &'static str,
        timestamp_utc_epoch_s: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        suite: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        thread: Option<&'a str>,
        comparison: &'a ComparisonRecord,
    },
    Record {
        schema: &'static str,
        timestamp_utc_epoch_s: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        suite: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        thread: Option<&'a str>,
        record: &'a TestTelemetryRecord,
    },
}

struct ThreadShard {
    path: PathBuf,
    buf: Vec<u8>,
}

impl ThreadShard {
    fn new(dir: &Path) -> Self {
        let pid = std::process::id();
        let tid = NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed);
        Self { path: dir.join(format!("shard_{pid}_{tid}.jsonl")), buf: Vec::with_capacity(4096) }
    }

    fn append(&mut self, event: &ShardEvent<'_>) {
        if let Ok(line) = serde_json::to_vec(event) {
            self.buf.extend_from_slice(&line);
            self.buf.push(b'\n');
            if self.buf.len() >= 16 * 1024 {
                self.flush();
            }
        }
    }

    fn flush(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(&self.path) {
            let _ = fh.write_all(&self.buf);
        }
        self.buf.clear();
    }
}

impl Drop for ThreadShard {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static THREAD_SHARD: RefCell<Option<ThreadShard>> = const { RefCell::new(None) };
}

fn emit(event: &ShardEvent<'_>) {
    let Some(dir) = shard_dir() else { return };
    THREAD_SHARD.with(|cell| {
        let mut slot = cell.borrow_mut();
        let shard = slot.get_or_insert_with(|| ThreadShard::new(dir));
        shard.append(event);
    });
}

/// Flushes buffered telemetry lines for the calling thread to its shard file.
pub fn flush_current_thread() {
    if !active() {
        return;
    }
    THREAD_SHARD.with(|cell| {
        if let Some(shard) = cell.borrow_mut().as_mut() {
            shard.flush();
        }
    });
}

/// Records a simulation run's size, timing, and resource metrics (no-op unless [`active()`]).
#[allow(clippy::too_many_arguments)]
pub fn record_run(
    model: &str,
    case_idx: usize,
    ok: bool,
    description: Option<&str>,
    problem_size: ProblemSize,
    timing: TimingMetrics,
    resources: ResourceMetrics,
    gpu: Option<GpuMetrics>,
    detail: Option<&str>,
) {
    if !active() {
        return;
    }
    let cur = std::thread::current();
    emit(&ShardEvent::Run {
        schema: SCHEMA_VERSION,
        timestamp_utc_epoch_s: now_epoch_s(),
        suite: current_suite(),
        thread: cur.name(),
        model,
        case_idx,
        ok,
        description: description.filter(|d| !d.trim().is_empty()),
        problem_size: &problem_size,
        timing: &timing,
        resources: &resources,
        gpu: gpu.as_ref(),
        detail,
    });
}

/// Records one numeric tolerance comparison (no-op unless [`active()`]).
pub fn record_comparison(label: &str, measured: f64, reference: f64, tol: f64, tol_kind: &str, meets: bool) {
    if !active() {
        return;
    }
    let abs_error = (measured - reference).abs();
    let rel_error = abs_error / reference.abs().max(1e-12);
    let comp = ComparisonRecord {
        label: label.to_string(),
        measured: measured.is_finite().then_some(measured),
        reference: reference.is_finite().then_some(reference),
        unit: String::new(),
        abs_error: abs_error.is_finite().then_some(abs_error),
        rel_error: rel_error.is_finite().then_some(rel_error),
        tolerance: ToleranceSpec {
            kind: tol_kind.to_string(),
            value: if tol.is_finite() { tol } else { 0.0 },
            unit: if tol_kind == "pct" { "%" } else { "" }.to_string(),
        },
        verdict: if meets { VERDICT_MEETS } else { VERDICT_OUTSIDE }.to_string(),
    };
    let cur = std::thread::current();
    emit(&ShardEvent::Comparison {
        schema: SCHEMA_VERSION,
        timestamp_utc_epoch_s: now_epoch_s(),
        suite: current_suite(),
        thread: cur.name(),
        comparison: &comp,
    });
}

/// Records a complete [`TestTelemetryRecord`] to the thread shard (no-op unless [`active()`]).
pub fn record_outcome(record: &TestTelemetryRecord) {
    if !active() {
        return;
    }
    let cur = std::thread::current();
    emit(&ShardEvent::Record {
        schema: SCHEMA_VERSION,
        timestamp_utc_epoch_s: now_epoch_s(),
        suite: current_suite(),
        thread: cur.name(),
        record,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn description_round_trips_in_record_and_shard_event() {
        let rec = TestTelemetryRecord {
            id: "thermal::slab_1d".into(),
            domain: "Thermal".into(),
            category: CATEGORY_VALIDATION.into(),
            title: "1D conduction slab".into(),
            description: "Checks steady 1D heat conduction across a slab against T0 + q*L/k.".into(),
            verdict: VERDICT_MEETS.into(),
            ..Default::default()
        };
        let json = serde_json::to_string(&rec).unwrap();
        let parsed: TestTelemetryRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.description, rec.description);

        let ev = ShardEvent::Run {
            schema: SCHEMA_VERSION,
            timestamp_utc_epoch_s: 1,
            suite: Some("thermal"),
            thread: Some("slab_1d"),
            model: "slab",
            case_idx: 0,
            ok: true,
            description: Some("Verifies steady slab conduction."),
            problem_size: &ProblemSize::default(),
            timing: &TimingMetrics::default(),
            resources: &ResourceMetrics::default(),
            gpu: None,
            detail: None,
        };
        let ev_val: serde_json::Value = serde_json::to_value(&ev).unwrap();
        assert_eq!(ev_val["description"], "Verifies steady slab conduction.");
        assert_eq!(ev_val["suite"], "thermal");
        assert_eq!(ev_val["thread"], "slab_1d");
    }
}
