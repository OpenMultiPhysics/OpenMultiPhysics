//! Core solver lifecycle features:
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
    let v = bld.add("el_vsource", "V1", 80.0, 120.0, &[("wave", ch("Sine")), ("amp", n(5.0)), ("freq", n(100.0))]);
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

    let periodic_metric = res.metrics.iter().find(|(_, name, _, _)| name == "periodic steady state");
    let (_, _, cycles, unit) = periodic_metric.expect("missing 'periodic steady state' metric");
    assert_eq!(unit, "cycles");
    assert!(*cycles >= 3.0 && *cycles < 10.0, "expected convergence in 3..10 cycles, got {cycles}");

    let residual_metric = res.metrics.iter().find(|(_, name, _, _)| name == "periodic steady state residual");
    let (_, _, residual, _) = residual_metric.expect("missing 'periodic steady state residual' metric");
    assert!(
        *residual <= p.study.periodic_tol,
        "periodic residual {residual:.3e} exceeded tolerance {:.3e}",
        p.study.periodic_tol
    );

    // Analytic steady-state capacitor voltage at integer cycle boundary t = k*T:
    // v_C(kT) = -V0 * (omega*R*C) / (1 + (omega*R*C)^2) = -2.252383 V.
    // The step is adaptive (local-error control); the residual of the periodic detector (2e-3 of the amplitude) and
    // the remaining start-up transient (< 5e-5) also enter. Observed -6.9e-5 relative, so 1.5e-4 is about twice that.
    let wrc = 2.0 * PI * 100.0 * 100.0 * 10e-6;
    let vc_exact = -5.0 * wrc / (1.0 + wrc * wrc);
    let vc_final = last(&res, "C1", "voltage");
    measure("vc_kT", vc_final, vc_exact);
    measure("t_final", t_final, f64::NAN);
    assert!(rel(vc_final, vc_exact) < 1.5e-4, "steady-state v_C(kT): got {vc_final:.6} V vs analytic {vc_exact:.6} V");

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
    let cp_file = TempFile::new("rc_checkpoint.omps");
    let cp_str = cp_file.path().to_string_lossy().into_owned();

    // Run 1: el_rc_step (tau = 1 ms, t_end = 5 ms = 5*tau) saving checkpoint to .omps
    let mut p1 = demo_id("el_rc_step");
    p1.study.save_checkpoint_file = cp_str.clone();
    let r1 = run(&p1, 0);

    let v_5tau = 5.0 * (1.0 - (-5.0_f64).exp()); // 4.966310265 V
    let v1_final = last(&r1, "C1", "voltage");
    measure("v_5tau", v1_final, v_5tau);
    // Observed 6.8e-7 V (1.4e-7 relative: time-stepping error of the output step); 1.5e-6 V is about twice that.
    assert!(
        (v1_final - v_5tau).abs() < 1.5e-6,
        "run 1 final capacitor voltage: got {v1_final:.6} V vs analytic {v_5tau:.6} V"
    );
    assert!(cp_file.path().is_file(), "checkpoint file '{}' was not created", cp_file.path().display());

    let cp = omp::run::load_checkpoint(cp_file.path()).expect("load saved .omps checkpoint");
    assert!(
        cp.circuit_states.iter().any(|(comp, key, val)| comp == "C1" && key == "ic" && (*val - v1_final).abs() < 1e-9),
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
    measure("v_restart_start", v2_start, v1_final);
    measure("v_10tau", v2_final, v_10tau);

    // The state is written and read back as stored (observed 3e-8 V from the first output sample after the restart).
    assert!(
        (v2_start - v1_final).abs() < 1e-7,
        "restarted run did not start near saved voltage: got {v2_start:.6} V vs saved {v1_final:.6} V"
    );
    // Observed 4e-9 V; 1e-8 V is about twice that.
    assert!(
        (v2_final - v_10tau).abs() < 1e-8,
        "restarted run final voltage did not settle cleanly to 5*(1 - e^-10) ≈ 5.0 V: got {v2_final:.6} V vs analytic {v_10tau:.6} V"
    );

    let audit = r2.audit.as_ref().expect("restarted run audit populated");
    assert_eq!(audit.status, AuditStatus::Pass, "restarted run audit failed: {}", audit.summary);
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
    assert_eq!(eq_check.status, AuditStatus::Pass, "mechanical equilibrium check did not pass: {}", eq_check.detail);
    let residual = eq_check.residual.expect("equilibrium check should report a residual");
    // Direct sparse linear static solve closes nodal force balance near machine precision (< 1e-4).
    assert!(residual < 1e-4, "expected equilibrium residual < 1e-4, got {residual:.3e} ({})", eq_check.detail);
}


// Soundness and performance regressions
mod merged_soundness_and_perf_regressions {
    // Integration regression tests for core FFI soundness, batched state queries, per-system
    // collision isolation, coupled multi-domain stepping parity, and graceful error guards.

    use crate::common::*;
    use omp::assemble::assemble;
    use omp::audit::AuditStatus;
    use omp::chrono::{BodySpec, Sim};
    use omp::model::{ContactMethod, sweep_freqs};
    use std::sync::{Arc, Barrier};

    #[test]
    fn ffi_cancel_arc_outlives_caller_and_clears_cleanly() {
        let mut sim = Sim::new(false).expect("create SMC Sim");
        sim.set_gravity([0.0, 0.0, -9.81]);
        let body = sim
            .body_add(&BodySpec { shape: 1, dims: [0.1, 0.1, 0.1], pos: [0.0, 0.0, 1.0], ..BodySpec::default() })
            .expect("add rigid sphere");

        // Attach an Arc<AtomicBool> and drop the caller's clone while Sim keeps ownership.
        let flag = Arc::new(AtomicBool::new(false));
        sim.set_cancel_arc(Some(Arc::clone(&flag)));
        drop(flag);

        sim.step(1e-3).expect("step while Sim owns cancel Arc");
        let st = sim.body_get(body);
        assert!(st.iter().all(|v| v.is_finite()), "non-finite body state: {st:?}");
        assert!(st[2] < 1.0, "expected body to fall under gravity, z = {}", st[2]);

        // Attach a tripped cancel flag, clear it, drop the caller clone, and continue stepping.
        let tripped = Arc::new(AtomicBool::new(true));
        sim.set_cancel_arc(Some(Arc::clone(&tripped)));
        sim.clear_cancel();
        drop(tripped);

        sim.step(1e-3).expect("step after clear_cancel");
        let st2 = sim.body_get(body);
        assert!(st2.iter().all(|v| v.is_finite()), "non-finite body state after clear_cancel: {st2:?}");
        assert!(st2[2] < st[2], "expected continued downward motion: {} -> {}", st[2], st2[2]);

        sim.set_cancel_arc(None);
    }

    #[test]
    fn batched_body_getter_and_num_contacts_parity() {
        // 1. Separated bodies: zero contacts both via num_contacts() and contacts().
        {
            let mut bld = B::new("separated bodies", "");
            let fl =
                bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.4)), ("restitution", n(0.1)), ("young", n(1e7))]);
            bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]));
            let ball =
                bld.add("body", "Ball", 200.0, 0.0, &[("pos", v3(0.0, 0.0, 1.0)), ("collide", b(true)), ("young", n(1e7))]);
            bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.1));
            let mut p = bld.p;
            p.study.gravity = [0.0, 0.0, -9.81];
            p.study.contact_method = ContactMethod::Smc;
            let mut built = assemble(&p, 0).expect("assemble separated model");
            built.sim.step(1e-3).expect("step separated model");
            assert_eq!(built.sim.num_contacts(), 0, "expected 0 contacts when sphere is airborne");
            assert!(built.sim.contacts(64).is_empty(), "expected empty contacts() when airborne");
        }

        // 2. Multi-body system with active SMC contacts on two spheres + one airborne sphere.
        let mut bld = B::new("batched getter and contacts", "");
        let fl = bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.4)), ("restitution", n(0.1)), ("young", n(1e7))]);
        bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]));
        for (name, pos) in [("BallA", [-1.0, 0.0, 0.098]), ("BallB", [1.0, 0.0, 0.098]), ("BallAir", [0.0, 0.0, 1.0])] {
            let id = bld.add(
                "body",
                name,
                200.0,
                0.0,
                &[("pos", v3(pos[0], pos[1], pos[2])), ("collide", b(true)), ("young", n(1e7))],
            );
            bld.set_geom(id, sphere_asset(name, [0.0; 3], 0.1));
        }
        let mut p = bld.p;
        p.study.gravity = [0.0, 0.0, -9.81];
        p.study.contact_method = ContactMethod::Smc;

        let mut built = assemble(&p, 0).expect("assemble multi-body model");
        assert_eq!(built.n_bodies, 4, "expected floor + 3 spheres");

        for _ in 0..40 {
            built.sim.step(1e-3).expect("step multi-body model");
        }

        // Empty batch must succeed cleanly.
        built.sim.bodies_get_batch(&[], &mut []).expect("empty bodies_get_batch");

        // Bit-for-bit parity between bodies_get_batch and per-body body_get across all bodies.
        let ids: Vec<i32> = (0..built.n_bodies as i32).collect();
        let mut batch = vec![[0.0f64; 16]; ids.len()];
        built.sim.bodies_get_batch(&ids, &mut batch).expect("bodies_get_batch");
        for (k, &id) in ids.iter().enumerate() {
            let single = built.sim.body_get(id);
            for j in 0..16 {
                assert!(single[j].is_finite(), "body {id} field {j} is non-finite");
                assert_eq!(
                    batch[k][j].to_bits(),
                    single[j].to_bits(),
                    "bodies_get_batch mismatch for body {id} field {j}: {} vs {}",
                    batch[k][j],
                    single[j]
                );
            }
        }

        let n_contacts = built.sim.num_contacts();
        let contacts = built.sim.contacts(n_contacts.max(64));
        assert!(n_contacts > 0, "expected active floor contacts on SMC spheres");
        assert_eq!(
            n_contacts,
            contacts.len(),
            "num_contacts() ({n_contacts}) must match contacts().len() ({})",
            contacts.len()
        );
    }

    #[test]
    fn per_system_collision_envelope_isolation() {
        let make_model = |name: &str, env: f64, margin: f64| -> Project {
            let mut bld = B::new(name, "");
            let bx = bld.add("body", "Block", 100.0, 100.0, &[("pos", v3(0.0, 0.0, 0.5)), ("collide", b(true))]);
            bld.set_geom(bx, box_asset("Block", [0.0; 3], [0.4, 0.4, 0.4], [0.0; 3]));
            let mut p = bld.p;
            p.study.contact_method = ContactMethod::Nsc;
            p.study.collision_envelope = env;
            p.study.collision_margin = margin;
            p
        };

        let (env_a, margin_a) = (0.004, 0.001);
        let (env_b, margin_b) = (0.020, 0.005);
        let p_a = make_model("Envelope A", env_a, margin_a);
        let p_b = make_model("Envelope B", env_b, margin_b);

        // Assemble both systems concurrently across several rounds and verify each retains its own
        // envelope and safe margin without cross-contamination.
        for round in 0..4 {
            let barrier = Barrier::new(2);
            let (mut built_a, mut built_b) = std::thread::scope(|s| {
                let ha = s.spawn(|| {
                    barrier.wait();
                    assemble(&p_a, 0).expect("assemble Envelope A")
                });
                let hb = s.spawn(|| {
                    barrier.wait();
                    assemble(&p_b, 0).expect("assemble Envelope B")
                });
                (ha.join().expect("thread A"), hb.join().expect("thread B"))
            });

            let col_a = built_a.sim.body_collision(0);
            let col_b = built_b.sim.body_collision(0);
            assert_eq!(col_a[3], 1.0, "round {round}: model A collision disabled");
            assert_eq!(col_b[3], 1.0, "round {round}: model B collision disabled");
            assert!(
                (col_a[0] - env_a).abs() < 1e-5 && (col_a[1] - margin_a).abs() < 1e-5,
                "round {round}: model A envelope/margin mutated: got ({}, {}), expected ({env_a}, {margin_a})",
                col_a[0],
                col_a[1]
            );
            assert!(
                (col_b[0] - env_b).abs() < 1e-5 && (col_b[1] - margin_b).abs() < 1e-5,
                "round {round}: model B envelope/margin mutated: got ({}, {}), expected ({env_b}, {margin_b})",
                col_b[0],
                col_b[1]
            );
        }
    }

    #[test]
    fn coupled_control_gas_and_switching_circuit_stepping_parity() {
        let assert_clean = |id: &str, case: usize| -> CaseResult {
            let p = demo_id(id);
            let r = run_case(&p, case, &AtomicBool::new(false), &mut |_| {});
            assert!(r.error.is_none(), "{id} case {case} failed: {:?}", r.error);
            assert!(!r.time.is_empty(), "{id} produced empty time vector");
            assert!(r.time.iter().all(|t| t.is_finite()), "{id} has non-finite time samples");
            for (ch, vals) in r.channels.iter().zip(&r.data) {
                assert_eq!(vals.len(), r.time.len(), "{id}: {}:{} length mismatch", ch.comp, ch.name);
                assert!(vals.iter().all(|v| v.is_finite()), "{id}: {}:{} contains non-finite values", ch.comp, ch.name);
            }
            let audit = r.audit.as_ref().unwrap_or_else(|| panic!("{id}: missing PhysicsAudit"));
            assert_eq!(
                audit.status,
                AuditStatus::Pass,
                "{id}: expected AuditStatus::Pass, got {:?} ({})",
                audit.status,
                audit.summary
            );
            r
        };

        // Coupled control + mechanics (PI cruise control driving a Chrono linear actuator on a slope).
        let r_ctl = assert_clean("ctl_cruise_control", 0);
        let v_end = last(&r_ctl, "Drive", "speed");
        assert!((v_end - 25.0).abs() < 0.1, "ctl_cruise_control final speed {v_end} m/s vs 25.0 m/s");

        // Gas dynamics (0D choked-orifice tank blowdown).
        let r_gas = assert_clean("gas_blowdown", 0);
        let p_end = last(&r_gas, "Tank", "pressure");
        // The tank has equilibrated with the 1 atm ambient after the 10 s run (a 10 L tank, 5 mm orifice): blowdown ends at
        // the ambient pressure. Observed 2.4e-9 relative, which is the tail of the exponential approach and below the
        // solver tolerance, so 1e-6 is the bound (the example's own reference table uses 1e-3).
        measure("blowdown_p_end", p_end, 101_325.0);
        assert!(rel(p_end, 101_325.0) < 1e-6, "gas_blowdown final pressure {p_end} Pa vs ambient 101325 Pa");

        // Nonlinear switching circuit (100 kHz MOSFET + Schottky diode buck converter).
        let r_el = assert_clean("el_buck", 0);
        let v_out = last(&r_el, "C1", "voltage");
        // Ideal buck converter, D = 0.5 from 24 V: V_out = D V_in = 12 V is an upper bound (the 100 kHz ripple of the
        // output capacitor, dI / (8 f C) = 27 mV peak to peak, is far below the drops). The non-synchronous drops lower it
        // by (1 - D) V_f of the Schottky diode (V_f at most 0.5 V gives 0.25 V) plus D I R_ds,on and I R_L of the inductor
        // (I = 5 A, together at most 0.15 V), so V_out > 11.6 V. Observed 11.837 V (-1.4 %).
        measure("buck_v_out", v_out, 12.0);
        assert!(v_out > 11.6 && v_out < 12.0, "el_buck final C1 voltage {v_out} V vs ideal 12 V (11.6 .. 12 V)");
    }

    #[test]
    fn empty_frequency_sweep_and_unknown_param_fail_gracefully() {
        // 1. Unknown case parameter key fails cleanly during assemble() and run_case() without panicking.
        let mut bld = B::new("unknown param guard", "");
        let body = bld.add(
            "body",
            "Block",
            100.0,
            100.0,
            &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", Value::Param("nonexistent_case_param".into()))],
        );
        bld.set_geom(body, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
        let p_bad = bld.p;

        let err = assemble(&p_bad, 0).err().expect("unknown case param must fail assembly");
        assert!(err.contains("nonexistent_case_param"), "expected error naming unknown param, got: {err}");
        let res = run_case(&p_bad, 0, &AtomicBool::new(false), &mut |_| {});
        assert!(res.error.is_some(), "run_case with unknown case param must return an error");

        // 2. Empty/degenerate frequency sweep inputs fail or clamp gracefully without panicking.
        let f0 = sweep_freqs(0.0, 0.0, 0, false);
        assert!(!f0.is_empty() && f0.iter().all(|v| v.is_finite() && *v > 0.0), "bad sweep_freqs(0,0,0): {f0:?}");
        let f1 = sweep_freqs(10.0, 5.0, 0, true);
        assert!(!f1.is_empty() && f1.iter().all(|v| v.is_finite() && *v > 0.0), "bad sweep_freqs(10,5,0): {f1:?}");

        let mut sim = Sim::new(false).expect("create Sim for empty freq sweep guard");
        sim.body_add(&BodySpec::default()).expect("add body");
        assert!(
            sim.freq_prepare(&[], 0.01).is_err(),
            "freq_prepare on empty slice must fail gracefully instead of panicking or causing UB"
        );
        assert!(
            sim.freq_response(&[], 0.01).is_err(),
            "freq_response on empty slice must fail gracefully instead of panicking or causing UB"
        );
    }
}
