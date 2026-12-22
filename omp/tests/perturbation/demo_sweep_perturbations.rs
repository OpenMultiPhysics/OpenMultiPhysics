//! Reusable registry-wide perturbation sweep across `omp::demos::demos()`.
//!
//! Each sweep applies one systematic physical or numerical perturbation (physical perturbations
//! `stiff x10`, `inertia x0.1`, `damp_zero`, `time x5` first; numerical/discretization perturbations
//! `dt/2`, `AutoAdaptive`, `SparseLU` second) to every eligible example in
//! the registry, bounding per-demo work for parameter/solver sweeps while running `time x5` for
//! the full 5x extended transient duration.
//!
//! Time budget: every sweep runs each eligible example once (about 600 models, a few seconds each), so expect 30 to 60
//! minutes per sweep in release mode on a laptop; `OMP_PERTURB_FILTER` narrows it. The sweeps stay opt-in for that
//! reason.
//!
//! Environment controls:
//! - `OMP_PERTURB_FILTER=<substr>`: restrict the sweep to demo IDs containing `<substr>` (case-insensitive).
//! - `OMP_RUN_CFD=1`: include GPU/LBM CFD demos (`cfd_*` / `cfd_domain`), skipped by default.
//! - `OMP_SKIP_SLOW=1`: skip Vehicle and Acoustics demos, matching `all_demos_run`.
//!
//! Acceptance criterion per perturbed demo:
//! 0. The unperturbed demo validates without errors (otherwise it is reported as a failure), and at least one demo per
//!    sweep runs to completion.
//! 1. Either `omp::validate::validate` rejects the perturbed model with an explicit error
//!    (e.g., an explicit CFL or parameter-domain guard; the first error of every rejected demo is printed, but any
//!    validation error is accepted as a rejection, there is no allow-list of guard messages), OR
//! 2. `run_case` finishes with `error.is_none()`, all channels/metrics/curves/spectra/modes are finite,
//!    all energy-efficiency channels/metrics stay within `[-0.1%, 100.1%]`, and `audit_case` does
//!    not return `AuditStatus::Fail` (`Warn` is accepted). Only the first active case of a demo is run, and transient
//!    runs of the non-`time x5` sweeps are cut to 400 steps.

use crate::common::*;
use crate::{
    check_energy_efficiencies_le_100, extend_transient_5x, scale_param_keys, validation_error_texts, zero_param_keys,
};
use omp::audit::{AuditStatus, audit_case};
use omp::model::{ContactMethod, Integrator, LinearSolver, SteppingMode};

/// Returns true when `p` uses an explicit CFL-limited mechanical/peridynamic time step whose
/// critical step scales inversely with elastic wave speed `sqrt(E / rho)`.
fn uses_explicit_cfl_step(p: &Project) -> bool {
    matches!(p.study.integrator, Integrator::Leapfrog | Integrator::EulerExplicitII | Integrator::EulerSemiImplicit)
        || p.components.iter().any(|c| c.kind == "peri_solid")
}

/// Scales the time step down by `1 / sqrt(wave_speed_sq_factor)` for explicit CFL-limited models
/// so a 10x stiffness or 0.1x inertia perturbation stays inside its mathematical Courant limit.
fn scale_explicit_cfl_dt(p: &mut Project, wave_speed_sq_factor: f64) {
    if p.study.kind == StudyKind::Transient && p.study.dt > 0.0 && uses_explicit_cfl_step(p) {
        let inv = 1.0 / wave_speed_sq_factor.sqrt();
        p.study.dt *= inv;
        if p.study.substeps.mech_dt > 0.0 {
            p.study.substeps.mech_dt *= inv;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Perturbation {
    // Physical perturbations first (at nominal dt, integrator, and solver)
    StiffX10,
    InertiaX01,
    DampZero,
    TimeExtend5x,
    // Numerical / discretization / solver perturbations second
    DtHalf,
    AutoAdaptive,
    SparseLu,
}

impl Perturbation {
    fn label(self) -> &'static str {
        match self {
            Perturbation::StiffX10 => "stiff x10",
            Perturbation::InertiaX01 => "inertia x0.1",
            Perturbation::DampZero => "damp_zero",
            Perturbation::TimeExtend5x => "time x5",
            Perturbation::DtHalf => "dt/2",
            Perturbation::AutoAdaptive => "AutoAdaptive",
            Perturbation::SparseLu => "SparseLU",
        }
    }
}

/// Applies `pert` to `p` and returns `false` if the perturbation does not apply to this study/model.
fn apply_perturbation(p: &mut Project, pert: Perturbation) -> bool {
    match pert {
        Perturbation::StiffX10 => {
            const KEYS: &[&str] = &[
                "E",
                "k",
                "k_spring",
                "k_axial",
                "kt",
                "kr",
                "young",
                "hydro_modulus",
                "stiffness",
                "bending",
                "Ex",
                "Ey",
                "Gxy",
                "e0",
                "e1",
                "e2",
            ];
            let has_any = p.components.iter().any(|c| KEYS.iter().any(|k| c.params.contains_key(*k)));
            if !has_any {
                return false;
            }
            scale_param_keys(p, KEYS, 10.0);
            scale_explicit_cfl_dt(p, 10.0);
            true
        }
        Perturbation::InertiaX01 => {
            const KEYS: &[&str] = &["mass", "m", "rho", "density", "inertia"];
            let has_any = p
                .components
                .iter()
                .any(|c| c.kind != "th_mass" && KEYS.iter().any(|k| c.params.contains_key(*k)));
            if !has_any {
                return false;
            }
            for c in &mut p.components {
                if c.kind == "th_mass" {
                    continue;
                }
                for &k in KEYS {
                    if let Some(v) = c.params.get_mut(k) {
                        match v {
                            Value::Num(x) if x.is_finite() && *x > 0.0 => *x *= 0.1,
                            Value::Vec3(a) => {
                                for x in a.iter_mut() {
                                    if x.is_finite() && *x > 0.0 {
                                        *x *= 0.1;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            scale_explicit_cfl_dt(p, 10.0);
            true
        }
        Perturbation::DampZero => {
            const KEYS: &[&str] =
                &["c", "beta", "alpha", "ray_alpha", "damping", "dissipation", "ct", "cr", "c_contact", "zeta"];
            let has_any = p.components.iter().any(|c| KEYS.iter().any(|k| c.params.contains_key(*k)));
            if !has_any {
                return false;
            }
            zero_param_keys(p, KEYS);
            true
        }
        Perturbation::TimeExtend5x => {
            if p.study.kind != StudyKind::Transient || !(p.study.t_end > 0.0 && p.study.dt > 0.0) {
                return false;
            }
            extend_transient_5x(p);
            true
        }
        Perturbation::DtHalf => {
            if p.study.kind != StudyKind::Transient || !(p.study.dt > 0.0) {
                return false;
            }
            p.study.dt *= 0.5;
            true
        }
        Perturbation::AutoAdaptive => {
            if p.study.kind != StudyKind::Transient {
                return false;
            }
            p.study.substeps.mode = SteppingMode::AutoAdaptive;
            true
        }
        Perturbation::SparseLu => {
            // Skip models that explicitly require a VI solver (NSC contact or clutch/brake/clearance).
            let needs_vi = p.study.contact_method == ContactMethod::Nsc
                || p.study.solver.is_some_and(|s| !s.is_direct())
                || p.components
                    .iter()
                    .any(|c| matches!(c.kind.as_str(), "clutch" | "brake" | "freewheel" | "clearance_joint"));
            if needs_vi {
                return false;
            }
            p.study.solver = Some(LinearSolver::SparseLU);
            p.study.solver_qr = false;
            true
        }
    }
}

/// Bounds per-demo step/sweep counts so registry-wide sweeps stay bounded in wall time.
fn bound_demo_work(p: &mut Project) {
    match p.study.kind {
        StudyKind::Transient if p.study.dt > 0.0 => {
            let max_t = p.study.dt * 400.0;
            if p.study.t_end > max_t {
                p.study.t_end = max_t;
            }
            if p.study.out_dt > p.study.t_end || p.study.out_dt <= 0.0 {
                p.study.out_dt = (p.study.t_end / 20.0).max(p.study.dt);
            }
        }
        StudyKind::Frequency => {
            p.study.n_freq = p.study.n_freq.min(40);
        }
        StudyKind::DcSweep => {
            p.study.dc_sweep.steps = p.study.dc_sweep.steps.min(21);
        }
        _ => {}
    }
}

fn check_finite(r: &CaseResult) -> Option<String> {
    if !r.time.iter().all(|t| t.is_finite()) {
        return Some("non-finite time".into());
    }
    for (ch, series) in r.channels.iter().zip(&r.data) {
        if !series.iter().all(|v| v.is_finite()) {
            return Some(format!("non-finite channel '{} | {}'", ch.comp, ch.name));
        }
    }
    for (comp, name, val, _) in &r.metrics {
        if !val.is_finite() {
            return Some(format!("non-finite metric '{comp} | {name}'"));
        }
    }
    for cv in &r.curves {
        if !(cv.x.iter().all(|v| v.is_finite()) && cv.y.iter().all(|v| v.is_finite())) {
            return Some(format!("non-finite curve '{} | {}'", cv.comp, cv.name));
        }
    }
    for sp in &r.spectra {
        if !(sp.freq.iter().all(|v| v.is_finite()) && sp.data.iter().all(|v| v.is_finite())) {
            return Some(format!("non-finite spectrum '{} | {}'", sp.comp, sp.name));
        }
    }
    for (k, m) in r.modes.iter().enumerate() {
        if !(m.freq.is_finite() && m.damping.is_finite()) {
            return Some(format!("non-finite mode {}", k + 1));
        }
    }
    None
}

/// Runs perturbation `pert` across all matching registry demos and asserts zero crashes,
/// runtime errors, non-finite outputs, or `AuditStatus::Fail` outcomes.
fn run_registry_sweep(pert: Perturbation) {
    let filter = std::env::var("OMP_PERTURB_FILTER").ok().map(|s| s.to_lowercase());
    let run_cfd = std::env::var("OMP_RUN_CFD").is_ok_and(|v| v == "1");
    let skip_slow = std::env::var("OMP_SKIP_SLOW").is_ok();

    let mut passed = 0usize;
    let mut rejected = 0usize;
    let mut skipped = 0usize;
    let mut failures: Vec<String> = Vec::new();
    let mut rejections: Vec<String> = Vec::new();

    for d in demos() {
        if let Some(ref fsub) = filter {
            if !d.id.to_lowercase().contains(fsub) {
                continue;
            }
        }
        if skip_slow && (d.topic == "Vehicle" || d.topic.starts_with("Acoustics")) {
            skipped += 1;
            continue;
        }

        let mut p = (d.build)();
        let is_cfd = d.id.starts_with("cfd_") || p.components.iter().any(|c| c.kind == "cfd_domain");
        if is_cfd && !run_cfd {
            skipped += 1;
            continue;
        }

        // a perturbed model may only be called "cleanly rejected" when the unperturbed demo itself is valid
        let base_errs = validation_error_texts(&p);
        if !base_errs.is_empty() {
            failures.push(format!(
                "{} [{}]: the unperturbed demo does not validate: {}",
                d.id,
                pert.label(),
                base_errs.join("; ")
            ));
            continue;
        }

        if !apply_perturbation(&mut p, pert) {
            skipped += 1;
            continue;
        }
        if pert != Perturbation::TimeExtend5x {
            bound_demo_work(&mut p);
        }

        let errs = validation_error_texts(&p);
        if !errs.is_empty() {
            rejected += 1;
            rejections.push(format!("{}: {}", d.id, errs[0]));
            continue;
        }

        let first_active = p.cases.cases.iter().position(|c| c.active).unwrap_or(0);
        let r = run_case(&p, first_active, &AtomicBool::new(false), &mut |_| {});
        if let Some(err) = r.error {
            failures.push(format!("{} [{}]: run error: {err}", d.id, pert.label()));
            continue;
        }
        if let Some(msg) = check_finite(&r) {
            failures.push(format!("{} [{}]: {msg}", d.id, pert.label()));
            continue;
        }
        if let Some(msg) = check_energy_efficiencies_le_100(&r) {
            failures.push(format!("{} [{}]: {msg}", d.id, pert.label()));
            continue;
        }
        let audit = audit_case(&p, &r);
        if audit.status == AuditStatus::Fail {
            failures.push(format!("{} [{}]: audit FAIL ({})", d.id, pert.label(), audit.summary));
            continue;
        }
        passed += 1;
    }

    eprintln!(
        "perturbation sweep [{}]: passed={passed}, cleanly_rejected={rejected}, skipped={skipped}, failed={}",
        pert.label(),
        failures.len()
    );
    let attempted = passed + rejected;
    measure(
        &format!("sweep_{}_rejected_fraction", pert.label().replace(' ', "_")),
        if attempted > 0 { rejected as f64 / attempted as f64 } else { f64::NAN },
        0.0,
    );
    measure(&format!("sweep_{}_passed", pert.label().replace(' ', "_")), passed as f64, f64::NAN);
    // first validation error of every rejected demo, so a rejection that is not an intended guard is visible
    for r in &rejections {
        eprintln!("perturbation sweep [{}]: rejected {r}", pert.label());
    }
    assert!(
        failures.is_empty(),
        "perturbation sweep [{}] had {} failure(s):\n{}",
        pert.label(),
        failures.len(),
        failures.join("\n")
    );
    // a sweep in which no demo was actually run proves nothing (everything rejected, skipped or filtered out)
    assert!(
        passed >= 1,
        "perturbation sweep [{}] ran no demo to completion (passed=0, cleanly_rejected={rejected}, skipped={skipped})",
        pert.label()
    );
}

// --- Physical perturbations first ---

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sweep_stiff_x10() {
    run_registry_sweep(Perturbation::StiffX10);
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sweep_inertia_x01() {
    run_registry_sweep(Perturbation::InertiaX01);
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sweep_damp_zero() {
    run_registry_sweep(Perturbation::DampZero);
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sweep_time_extend_5x() {
    run_registry_sweep(Perturbation::TimeExtend5x);
}

// --- Numerical / discretization / solver perturbations second ---

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sweep_dt_half() {
    run_registry_sweep(Perturbation::DtHalf);
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sweep_auto_adaptive() {
    run_registry_sweep(Perturbation::AutoAdaptive);
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sweep_sparse_lu() {
    run_registry_sweep(Perturbation::SparseLu);
}
