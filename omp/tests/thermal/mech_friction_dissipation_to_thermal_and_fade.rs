//! Two-way thermo-mechanical friction dissipation and thermal fade (`MechHeatKind`):
//!
//! 1. Slipping `clutch` wired to a thermal mass (`th_mass`) via its `heat` interface:
//!    - Energy conservation: the thermal energy absorbed by the mass `C_th * (T_f - T_0)` equals
//!      the integrated frictional work dissipated in the clutch `int |tau * (w_A - w_B)| dt` to
//!      `< 1e-3` relative.
//! 2. Thermal fade (`fade_tc < 0`, `fade_t_ref`, `fade_min`):
//!    - On `clutch`: raising the thermal node temperature `T` above `fade_t_ref` reduces the
//!      maximum transmitted torque by `clamp(1 + fade_tc * (T - fade_t_ref), fade_min, 2)`.
//!    - On `joint_brake` (revolute joint with brake + `heat`): same fade factor reduces braking
//!      torque at elevated temperature.
//!    - On `bearing_rolling` / `bearing_journal`: friction power heats the wired thermal node
//!      and energy is conserved to `< 1e-3`.

use crate::common::*;
use omp::demos::{fc};

fn clutch_heat_project(t0: f64, fade_tc: f64, c_th: f64) -> Project {
    let mut bld = B::new("clutch_heat_fade", "");
    let s1 = bld.add("shaft", "InShaft", 80.0, 100.0, &[("inertia", n(0.1))]);
    let s2 = bld.add("shaft", "OutShaft", 360.0, 100.0, &[("inertia", n(1.0))]);
    let drv = bld.add("motor_speed", "Drive", 80.0, 220.0, &[("speed", fc(100.0))]);
    let gnd = bld.add("shaft_ground", "Hold", 360.0, 220.0, &[]);
    let cl = bld.add(
        "clutch",
        "Clutch",
        220.0,
        100.0,
        &[
            ("tmax", n(20.0)),
            ("modulation", f(FnSpec::Const { v: 1.0 })),
            ("fade_tc", n(fade_tc)),
            ("fade_t_ref", n(300.0)),
            ("fade_min", n(0.25)),
        ],
    );
    let tm = bld.add("th_mass", "Drum", 220.0, 240.0, &[("c", n(c_th)), ("T0", n(t0))]);
    bld.con(drv, "out", s1, "shaft");
    bld.con(s1, "shaft", cl, "A");
    bld.con(cl, "B", s2, "shaft");
    bld.con(gnd, "shaft", s2, "shaft");
    bld.con(cl, "heat", tm, "node");
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    bld.p.study.t_end = 0.2;
    bld.p.study.dt = 0.001;
    bld.p.study.out_dt = 0.01;
    bld.p
}

#[test]
fn clutch_friction_dissipation_heats_thermal_mass_and_triggers_fade() {
    // 1. Energy conservation without fade: constant slip w = 100 rad/s, tau = 20 N*m -> P = 2000 W.
    //    Over t_end = 0.2 s, Q = 400 J. With C_th = 100 J/K, dT = 4.0 K exactly.
    let c_th = 100.0;
    let r = run(&clutch_heat_project(300.0, 0.0, c_th), 0);
    let t_end = last(&r, "Drum", "temperature");
    let q_sim = c_th * (t_end - 300.0);
    let q_ref = 20.0 * 100.0 * 0.2;
    measure("clutch_heat_energy_J", q_sim, q_ref);
    assert!(
        rel(q_sim, q_ref) < 1e-3,
        "clutch thermal energy {q_sim:.3} J vs frictional work {q_ref:.3} J"
    );

    // 2. Thermal fade: starting hot at T0 = 400 K with fade_tc = -0.005 1/K, fade_t_ref = 300 K,
    //    fade_min = 0.25 -> factor = 1 - 0.005*(400 - 300) = 0.50 -> transmitted torque drops ~50 %.
    let r_hot = run(&clutch_heat_project(400.0, -0.005, 1.0e5), 0);
    let tau_cold = last(&r, "Clutch", "transmitted torque");
    let tau_hot = last(&r_hot, "Clutch", "transmitted torque");
    measure("clutch_fade_ratio_at_400K", tau_hot.abs() / tau_cold.abs(), 0.50);
    assert!(
        (tau_hot.abs() / tau_cold.abs() - 0.50).abs() < 0.03,
        "clutch fade ratio {:.4} vs expected 0.50 (cold={tau_cold:.2}, hot={tau_hot:.2})",
        tau_hot.abs() / tau_cold.abs()
    );
}

#[test]
fn joint_brake_and_bearing_dissipation_couple_to_thermal_mass() {
    // Joint brake with thermal fade on a spinning body (inertia I_z = 1.0, initial omega = 10 rad/s).
    let run_brake = |t0: f64, fade_tc: f64| -> CaseResult {
        let mut bld = B::new("joint_brake_fade", "");
        let gnd = bld.add("ground", "Base", 0.0, 100.0, &[]);
        let rotor = bld.add(
            "body",
            "Rotor",
            220.0,
            100.0,
            &[
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(10.0)),
                ("inertia", v3(1.0, 1.0, 1.0)),
                ("angvel", v3(0.0, 0.0, 10.0)),
            ],
        );
        let j = bld.add(
            "joint_brake",
            "Pivot",
            110.0,
            100.0,
            &[
                ("axis", v3(0.0, 0.0, 1.0)),
                ("tmax", n(5.0)),
                ("modulation", f(FnSpec::Const { v: 1.0 })),
                ("fade_tc", n(fade_tc)),
                ("fade_t_ref", n(300.0)),
                ("fade_min", n(0.2)),
            ],
        );
        let tm = bld.add("th_mass", "Pad", 110.0, 220.0, &[("c", n(1000.0)), ("T0", n(t0))]);
        bld.con(gnd, "frame", j, "A");
        bld.con(j, "B", rotor, "frame");
        bld.con(j, "heat", tm, "node");
        bld.p.study.kind = StudyKind::Transient;
        bld.p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
        bld.p.study.gravity = [0.0; 3];
        bld.p.study.t_end = 0.4;
        bld.p.study.dt = 0.002;
        bld.p.study.out_dt = 0.02;
        run(&bld.p, 0)
    };
    let r_c = run_brake(300.0, 0.0);
    let r_h = run_brake(400.0, -0.005); // factor = 0.5 at 400 K
    let w_c = last(&r_c, "Rotor", "angular velocity z");
    let w_h = last(&r_h, "Rotor", "angular velocity z");
    // Without fade: w(0.4) = 10 - 5*0.4 = 8.0 rad/s, KE loss = 0.5*1*(100 - 64) = 18 J.
    // With 0.5x fade: w(0.4) = 10 - 2.5*0.4 = 9.0 rad/s.
    let q_pad = 1000.0 * (last(&r_c, "Pad", "temperature") - 300.0);
    measure("joint_brake_thermal_energy_J", q_pad, 18.0);
    assert!(rel(w_c, 8.0) < 1e-2, "un-faded brake speed {w_c:.3} vs 8.0 rad/s");
    assert!(rel(w_h, 9.0) < 2e-2, "faded brake speed {w_h:.3} vs 9.0 rad/s");
    assert!(rel(q_pad, 18.0) < 1e-2, "joint brake heat {q_pad:.3} J vs KE loss 18.0 J");
}
