//! Shared pieces of the checkpoint tests: a thermal RC cooling model whose ambient ramps with the time (so a wrong clock
//! after a resume shows), a session that holds it, and polling helpers with time limits.

use crate::common::mcp::{call, ok};
use crate::common::*;
use omp::mcp::tools::Local;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Heat capacity [J/K], resistance [K/W] and time constant of the model: tau = R C = 50 s.
pub const C: f64 = 100.0;
pub const R: f64 = 0.5;
pub const TAU: f64 = C * R;
pub const T0: f64 = 400.0;
/// Ambient temperature [K] = AMB_A + AMB_B t.
pub const AMB_A: f64 = 300.0;
pub const AMB_B: f64 = 0.5;
pub const DT: f64 = 0.05;
pub const OUT_DT: f64 = 1.0;

/// A thermal mass of 100 J/K (400 K at the start) cooling through 0.5 K/W to an ambient that ramps 300 K + 0.5 K/s * t.
pub fn rc_project(t_end: f64) -> Project {
    let mut b = B::new("rc_ramp", "");
    let m = b.add("th_mass", "Body", 150.0, 200.0, &[("c", n(C)), ("T0", n(T0))]);
    let k = b.add("th_conduction", "Rth", 300.0, 200.0, &[("r", n(R))]);
    let a = b.add("th_temperature", "Amb", 450.0, 200.0, &[("T", f(FnSpec::Ramp { y0: AMB_A, slope: AMB_B }))]);
    b.con(k, "a", m, "node");
    b.con(k, "b", a, "node");
    let mut p = b.p;
    p.study.t_end = t_end;
    p.study.dt = DT;
    p.study.out_dt = OUT_DT;
    // resume needs the fixed step (the clock of a resumed run is carried by the step count)
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    p
}

/// Analytic temperature of the model at time `t`: C dT/dt = (Ta(t) - T) / R with Ta = a + b t gives
/// T = a + b (t - tau) + (T0 - a + b tau) exp(-t / tau).
pub fn analytic(t: f64) -> f64 {
    AMB_A + AMB_B * (t - TAU) + (T0 - AMB_A + AMB_B * TAU) * (-t / TAU).exp()
}

pub fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("omp_ckpt_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A session that holds `p` (saved to `dir` and opened from there).
pub fn session(p: &Project, dir: &Path, name: &str) -> Local {
    let file = dir.join(format!("{name}.json"));
    omp::run::save_file(&file, p, None).expect("save model");
    let l = Local::new();
    ok(&l, "open_model", json!({"path": file.display().to_string()}));
    l
}

/// Waits until `f` gives a value; fails after `secs`.
pub fn wait_for<T>(secs: u64, what: &str, mut f: impl FnMut() -> Option<T>) -> T {
    let t0 = Instant::now();
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(t0.elapsed() < Duration::from_secs(secs), "waited {secs} s for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

pub fn job_id(reply: &str) -> String {
    reply.split_whitespace().nth(1).unwrap_or_else(|| panic!("no job id in: {reply}")).to_string()
}

/// The partial case of a checkpoint file, when the file can be read and holds one.
pub fn partial_case(path: &Path) -> Option<omp::run::CaseResult> {
    let (_, results, _, _) = omp::run::load_file_full(path).ok()?;
    results.into_iter().find(|r| r.partial_info().is_some() && r.sample_count() > 1)
}

/// Runs `p` without a checkpoint in a fresh session and returns its first case.
pub fn reference_run(p: &Project, dir: &Path, name: &str) -> omp::run::CaseResult {
    let l = session(p, dir, name);
    let text = ok(&l, "run_study", json!({}));
    assert!(!text.contains("FAILED"), "{text}");
    let out = dir.join(format!("{name}.ompr"));
    ok(&l, "save_model", json!({"path": out.display().to_string(), "with_results": true}));
    let (_, mut results, _, _) = omp::run::load_file_full(&out).expect("load reference");
    results.remove(0)
}

/// The samples of channel `comp` / `name` of a result (also of one that was loaded from a file).
pub fn series(r: &omp::run::CaseResult, comp: &str, name: &str) -> Vec<f64> {
    let k = r
        .channels
        .iter()
        .position(|c| c.comp == comp && c.name == name)
        .unwrap_or_else(|| panic!("no channel {comp} / {name}"));
    r.channel_cow(k).into_owned()
}

/// The sample times of a result (also of one that was loaded from a file).
pub fn times(r: &omp::run::CaseResult) -> Vec<f64> {
    r.time_cow().into_owned()
}

pub fn must_fail(l: &Local, tool: &str, args: serde_json::Value) -> String {
    call(l, tool, args).expect_err("the call must be refused")
}
