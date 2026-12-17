//! J22 / J28: End-of-run interface energy-error summary across non-iterated co-simulation couplings.
//!
//! Verifies:
//! 1. A coupled DC motor driving a Chrono flywheel shaft and heating a lumped thermal mass reports
//!    both `circuit <-> shaft` and `circuit <-> thermal` energy errors in `res.log`
//!    (`coupling energy summary: ...`) and in structured `res.metrics`
//!    (`("Coupling", "<iface> energy error", pct, "%")`).
//! 2. Halving the macro step size (`dt -> dt / 2`) cleanly reduces the reported interface energy
//!    errors (`err_fine < 0.7 * err_coarse`) on both coupling interfaces.
//! 3. A sufficiently coarse step exceeding the 2% threshold emits an actionable warning advising
//!    the user to reduce `dt` or enable coupling sub-iterations.
//! 4. Pure single-domain transient runs (electrical-only and mechanics-only) emit zero coupling
//!    energy summary lines and zero `"Coupling"` metrics.

use crate::common::*;

fn build_dc_motor_shaft_thermal(dt: f64) -> Project {
    let mut b = B::new("DC motor flywheel thermal coupling", "");
    let src = b.add("el_vsource", "Supply", 100.0, 120.0, &[("dc", n(24.0))]);
    let gnd = b.add("el_ground", "GND", 100.0, 260.0, &[]);
    let motor = b.add(
        "el_dc_motor",
        "Motor",
        280.0,
        160.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(0.5)),
            ("la", n(1.5e-3)),
            ("k", n(0.06)),
            ("thermal", Value::Bool(true)),
            ("c_th", n(0.0)),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
        ],
    );
    let shaft = b.add("shaft", "Flywheel", 480.0, 160.0, &[("inertia", n(1.0e-3))]);
    let stator = b.add("th_mass", "Stator", 280.0, 320.0, &[("c", n(50.0)), ("T0", n(293.15))]);

    b.con(src, "p", motor, "p");
    b.con(src, "n", gnd, "p");
    b.con(motor, "n", gnd, "p");
    b.con(motor, "shaft", shaft, "shaft");
    b.con(motor, "heat", stator, "node");

    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.25;
    p.study.dt = dt;
    p.study.out_dt = 0.025;
    p
}

#[test]
fn cosim_interface_energy_error_reports_and_shrinks_with_step_halving() {
    let r_coarse = run(&build_dc_motor_shaft_thermal(1.0e-2), 0);
    let r_fine = run(&build_dc_motor_shaft_thermal(5.0e-3), 0);

    // 1. Both runs emit the end-of-run coupling energy summary in `res.log`.
    for (label, r) in [("coarse", &r_coarse), ("fine", &r_fine)] {
        let summary = r
            .log
            .iter()
            .find(|l| l.contains("coupling energy summary:"))
            .unwrap_or_else(|| panic!("{label}: missing 'coupling energy summary:' line in log:\n{}", r.log.join("\n")));
        assert!(
            summary.contains("circuit <-> shaft"),
            "{label}: summary missing 'circuit <-> shaft': {summary}"
        );
        assert!(
            summary.contains("circuit <-> thermal"),
            "{label}: summary missing 'circuit <-> thermal': {summary}"
        );
    }

    // 2. Structured metrics ("Coupling", "<iface> energy error", pct, "%") are populated.
    let shaft_coarse = metric(&r_coarse, "Coupling", "circuit <-> shaft energy error");
    let shaft_fine = metric(&r_fine, "Coupling", "circuit <-> shaft energy error");
    let therm_coarse = metric(&r_coarse, "Coupling", "circuit <-> thermal energy error");
    let therm_fine = metric(&r_fine, "Coupling", "circuit <-> thermal energy error");

    assert!(
        r_coarse.metrics.iter().any(|m| m.0 == "Coupling" && m.1 == "circuit <-> shaft energy error" && m.3 == "%"),
        "expected '%' unit on circuit <-> shaft energy error metric"
    );
    assert!(
        r_coarse.metrics.iter().any(|m| m.0 == "Coupling" && m.1 == "circuit <-> thermal energy error" && m.3 == "%"),
        "expected '%' unit on circuit <-> thermal energy error metric"
    );

    // 3. Step-halving cleanly reduces the reported interface energy error (< 0.7x).
    assert!(shaft_coarse > 0.05, "expected non-trivial coarse shaft coupling error, got {shaft_coarse:.4}%");
    assert!(
        shaft_fine < 0.7 * shaft_coarse,
        "step-halving did not reduce circuit <-> shaft energy error cleanly: fine={shaft_fine:.4}% vs coarse={shaft_coarse:.4}%"
    );
    assert!(therm_coarse > 0.05, "expected non-trivial coarse thermal coupling error, got {therm_coarse:.4}%");
    assert!(
        therm_fine < 0.7 * therm_coarse,
        "step-halving did not reduce circuit <-> thermal energy error cleanly: fine={therm_fine:.4}% vs coarse={therm_coarse:.4}%"
    );

    // 4. An overly coarse step (> 2% interface energy error) emits the advisory warning.
    let r_very_coarse = run(&build_dc_motor_shaft_thermal(2.5e-2), 0);
    let err_vc = metric(&r_very_coarse, "Coupling", "circuit <-> thermal energy error")
        .max(metric(&r_very_coarse, "Coupling", "circuit <-> shaft energy error"));
    assert!(err_vc > 2.0, "expected > 2% coupling error at dt=25ms, got {err_vc:.3}%");
    assert!(
        r_very_coarse.log.iter().any(|l| l.contains("warning: coupling interface energy error exceeds")),
        "expected > 2% coupling energy warning in log at dt=25ms:\n{}",
        r_very_coarse.log.join("\n")
    );
}

#[test]
fn single_domain_models_emit_no_coupling_energy_error() {
    // 1. Pure single-domain electrical circuit (voltage source + resistor + ground).
    {
        let mut b = B::new("Pure circuit", "");
        let v = b.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(12.0))]);
        let r = b.add("el_resistor", "R", 200.0, 0.0, &[("r", n(10.0))]);
        let g = b.add("el_ground", "GND", 100.0, 150.0, &[]);
        b.con(v, "p", r, "p");
        b.con(r, "n", g, "p");
        b.con(v, "n", g, "p");
        b.p.study.kind = StudyKind::Transient;
        b.p.study.t_end = 0.05;
        b.p.study.dt = 1.0e-3;
        b.p.study.out_dt = 5.0e-3;

        let res = run(&b.p, 0);
        assert!(
            !res.log.iter().any(|l| l.contains("coupling energy summary:")),
            "pure circuit must not emit coupling energy summary:\n{}",
            res.log.join("\n")
        );
        assert!(
            !res.metrics.iter().any(|m| m.0 == "Coupling"),
            "pure circuit must not emit Coupling metrics: {:?}",
            res.metrics
        );
    }

    // 2. Pure single-domain mechanics (free spinning shaft).
    {
        let mut b = B::new("Pure shaft", "");
        b.add("shaft", "Flywheel", 0.0, 0.0, &[("inertia", n(0.1)), ("speed0", n(10.0))]);
        b.p.study.kind = StudyKind::Transient;
        b.p.study.gravity = [0.0; 3];
        b.p.study.t_end = 0.05;
        b.p.study.dt = 2.0e-3;
        b.p.study.out_dt = 1.0e-2;

        let res = run(&b.p, 0);
        assert!(
            !res.log.iter().any(|l| l.contains("coupling energy summary:")),
            "pure shaft must not emit coupling energy summary:\n{}",
            res.log.join("\n")
        );
        assert!(
            !res.metrics.iter().any(|m| m.0 == "Coupling"),
            "pure shaft must not emit Coupling metrics: {:?}",
            res.metrics
        );
    }
}
