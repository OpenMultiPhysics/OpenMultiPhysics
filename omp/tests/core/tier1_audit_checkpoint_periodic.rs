//! Tier 1 core solver lifecycle features:
//!
//! 1. **Periodic steady-state auto-stop**: sine-driven RC circuit ($V_0 = 5\text{ V}$,
//!    $f = 100\text{ Hz}$, $T = 0.01\text{ s}$, $R = 100\,\Omega$, $C = 10\,\mu\text{F}$,
//!    $\tau = RC = 1\text{ ms} = T/10$). Analytic steady-state phasor solution
//!    $V_C(j\omega) = V_0 / (1 + j\omega RC)$ with $\omega RC = 0.2\pi$ gives
//!    $v_C(kT) = -V_0 \omega RC / (1 + (\omega RC)^2) = -2.252383\text{ V}$ at integer cycle
//!    boundaries and peak amplitude $|V_C| = V_0 / \sqrt{1 + (\omega RC)^2} = 4.233638\text{ V}$.
//!    The natural transient decays as $e^{-10 t/T} < 5\times 10^{-5}$ after one cycle, so
//!    `auto_stop_periodic` with `periodic_min_cycles = 3` and `periodic_tol = 2e-3` stops well
//!    before $t_{\text{end}} = 0.5\text{ s}$.
//! 2. **`.omps` state checkpoint save & restart**: `el_rc_step` ($V = 5\text{ V}$, $R = 1\text{ k}\Omega$,
//!    $C = 1\,\mu\text{F}$, $\tau = 1\text{ ms}$, $t_{\text{end}} = 5\text{ ms} = 5\tau$) reaches
//!    $v_C(5\tau) = 5(1 - e^{-5}) = 4.966310\text{ V}$. Restarting a second $5\tau$ run from the
//!    saved `.omps` checkpoint starts at $v_C \approx 4.96631\text{ V}$ and continues along the
//!    exact exponential to $v_C(10\tau) = 5(1 - e^{-10}) = 4.999773\text{ V}$.
//! 3. **`PhysicsFlags` & `PhysicsAudit`**: legacy model migration stamps
//!    `physics_flags.baseline_version = "0.4.0-legacy"`, and a static `csg_bracket` solve passes
//!    both numerical integrity and static mechanical force equilibrium
//!    ($|\sum \mathbf{F}_{\text{applied}} + \sum \mathbf{F}_{\text{reaction}}| / |F| < 10^{-4}$).

use crate::common::*;
use omp::audit::AuditStatus;
use omp::model::PhysicsFlags;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str) -> Self {
        Self(std::env::temp_dir().join(format!("omp_test_{}_{tag}", std::process::id())))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn periodic_steady_state_auto_stop() {
    let mut bld = B::new("RC sine periodic", "");
    let v = bld.add(
        "el_vsource",
        "V1",
        80.0,
        120.0,
        &[("wave", ch("Sine")), ("amp", n(5.0)), ("freq", n(100.0))],
    );
    let r = bld.add("el_resistor", "R1", 260.0, 60.0, &[("r", n(100.0))]);
    let c = bld.add("el_capacitor", "C1", 440.0, 120.0, &[("c", n(10e-6))]);
    let g = bld.add("el_ground", "GND", 260.0, 220.0, &[]);
    bld.con(v, "p", r, "p");
    bld.con(r, "n", c, "p");
    bld.con(c, "n", g, "p");
    bld.con(v, "n", g, "p");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.5;
    p.study.dt = 1e-4;
    p.study.out_dt = 2e-4;
    p.study.auto_stop_periodic = true;
    p.study.periodic_period = 0.01;
    p.study.periodic_tol = 2e-3;
    p.study.periodic_min_cycles = 3;

    let res = run(&p, 0);

    let t_final = *res.time.last().expect("non-empty time history");
    assert!(
        t_final < 0.1 && t_final >= 0.03 - 1e-6,
        "expected early stop well before 0.5 s (>= 3 cycles = 0.03 s), got t_final = {t_final:.6} s"
    );

    let periodic_metric = res
        .metrics
        .iter()
        .find(|(_, name, _, _)| name == "periodic steady state");
    let (_, _, cycles, unit) = periodic_metric.expect("missing 'periodic steady state' metric");
    assert_eq!(unit, "cycles");
    assert!(
        *cycles >= 3.0 && *cycles < 10.0,
        "expected convergence in 3..10 cycles, got {cycles}"
    );

    let residual_metric = res
        .metrics
        .iter()
        .find(|(_, name, _, _)| name == "periodic steady state residual");
    let (_, _, residual, _) = residual_metric.expect("missing 'periodic steady state residual' metric");
    assert!(
        *residual <= p.study.periodic_tol,
        "periodic residual {residual:.3e} exceeded tolerance {:.3e}",
        p.study.periodic_tol
    );

    // Analytic steady-state capacitor voltage at integer cycle boundary t = k*T:
    // v_C(kT) = -V0 * (omega*R*C) / (1 + (omega*R*C)^2) = -2.252383 V.
    // TR-BDF2 at dt = T/100 has < 0.1% phase/amplitude discretization error; assert within 0.5%.
    let wrc = 2.0 * PI * 100.0 * 100.0 * 10e-6;
    let vc_exact = -5.0 * wrc / (1.0 + wrc * wrc);
    let vc_final = last(&res, "C1", "voltage");
    assert!(
        rel(vc_final, vc_exact) < 5e-3,
        "steady-state v_C(kT): got {vc_final:.6} V vs analytic {vc_exact:.6} V"
    );

    let audit = res.audit.as_ref().expect("physics audit should be populated");
    assert_eq!(
        audit.status,
        AuditStatus::Pass,
        "expected AuditStatus::Pass, got {:?} ({})",
        audit.status,
        audit.summary
    );
}

#[test]
fn checkpoint_omps_save_and_restart() {
    let cp_file = TempFile::new("tier1_rc_checkpoint.omps");
    let cp_str = cp_file.path().to_string_lossy().into_owned();

    // Run 1: el_rc_step (tau = 1 ms, t_end = 5 ms = 5*tau) saving checkpoint to .omps
    let mut p1 = demo_id("el_rc_step");
    p1.study.save_checkpoint_file = cp_str.clone();
    let r1 = run(&p1, 0);

    let v_5tau = 5.0 * (1.0 - (-5.0_f64).exp()); // 4.966310265 V
    let v1_final = last(&r1, "C1", "voltage");
    assert!(
        (v1_final - v_5tau).abs() < 1e-3,
        "run 1 final capacitor voltage: got {v1_final:.6} V vs analytic {v_5tau:.6} V"
    );
    assert!(
        cp_file.path().is_file(),
        "checkpoint file '{}' was not created",
        cp_file.path().display()
    );

    let cp = omp::run::load_checkpoint(cp_file.path()).expect("load saved .omps checkpoint");
    assert!(
        cp.circuit_states
            .iter()
            .any(|(comp, key, val)| comp == "C1" && key == "ic" && (*val - v1_final).abs() < 1e-9),
        "checkpoint missing C1 ic state matching {v1_final:.6} V: {:?}",
        cp.circuit_states
    );

    // Run 2: restart el_rc_step from the saved .omps checkpoint for another 5*tau (total 10*tau)
    let mut p2 = demo_id("el_rc_step");
    p2.study.restart_file = cp_str;
    let r2 = run(&p2, 0);

    let vc2 = channel(&r2, "C1", "voltage");
    let v2_start = *vc2.first().expect("non-empty restarted voltage channel");
    let v2_final = *vc2.last().expect("non-empty restarted voltage channel");
    let v_10tau = 5.0 * (1.0 - (-10.0_f64).exp()); // 4.999773000 V

    assert!(
        (v2_start - v1_final).abs() < 1e-3,
        "restarted run did not start near saved voltage: got {v2_start:.6} V vs saved {v1_final:.6} V"
    );
    assert!(
        (v2_final - v_10tau).abs() < 1e-3,
        "restarted run final voltage did not settle cleanly to 5*(1 - e^-10) ≈ 5.0 V: got {v2_final:.6} V vs analytic {v_10tau:.6} V"
    );

    let audit = r2.audit.as_ref().expect("restarted run audit populated");
    assert_eq!(
        audit.status,
        AuditStatus::Pass,
        "restarted run audit failed: {}",
        audit.summary
    );
}

#[test]
fn physics_flags_migration_and_csg_bracket_audit() {
    // Fresh projects stamp the current engine version as baseline.
    let fresh = Project::default();
    assert_eq!(fresh.physics_flags.baseline_version, omp::VERSION);

    // Legacy model without physics_flags gets stamped with "0.4.0-legacy" on migration.
    let mut legacy = demo_id("el_rc_step");
    legacy.format = 0;
    legacy.physics_flags = PhysicsFlags::default();
    let _ = omp::migrate::migrate(&mut legacy);
    assert_eq!(
        legacy.physics_flags.baseline_version, "0.4.0-legacy",
        "migrated legacy model should stamp baseline_version"
    );
    assert!(legacy.physics_flags.enabled("future_flag", true));
    assert!(!legacy.physics_flags.enabled("future_flag", false));
    legacy.physics_flags.flags.insert("future_flag".into(), false);
    assert!(!legacy.physics_flags.enabled("future_flag", true));

    // Also verify a current-format model lacking physics_flags gets stamped on migrate().
    let mut v3_unstamped = demo_id("el_rc_step");
    v3_unstamped.physics_flags = PhysicsFlags::default();
    let _ = omp::migrate::migrate(&mut v3_unstamped);
    assert_eq!(v3_unstamped.physics_flags.baseline_version, "0.4.0-legacy");

    // Static csg_bracket run must pass PhysicsAudit including static mechanical equilibrium.
    let p = demo_id("csg_bracket");
    let r = run(&p, 0);
    let audit = r.audit.as_ref().expect("csg_bracket audit should be populated");
    assert_eq!(
        audit.status,
        AuditStatus::Pass,
        "expected csg_bracket AuditStatus::Pass, got {:?} ({})",
        audit.status,
        audit.summary
    );

    let eq_check = audit
        .checks
        .iter()
        .find(|c| c.category == "Mechanics" && c.name == "Static force equilibrium")
        .unwrap_or_else(|| panic!("missing static force equilibrium check in {:?}", audit.checks));
    assert_eq!(
        eq_check.status,
        AuditStatus::Pass,
        "mechanical equilibrium check did not pass: {}",
        eq_check.detail
    );
    let residual = eq_check.residual.expect("equilibrium check should report a residual");
    // Direct sparse linear static solve closes nodal force balance near machine precision (< 1e-4).
    assert!(
        residual < 1e-4,
        "expected equilibrium residual < 1e-4, got {residual:.3e} ({})",
        eq_check.detail
    );
}
