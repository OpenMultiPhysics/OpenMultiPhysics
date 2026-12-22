//! The Marder tracked vehicle (~33 t total mass, `Marder_Chassis::m_body_mass = 25 000 kg`, simple open driveline)
//! with the simple-map engine and automatic simple-map transmission accelerates from rest on rigid ground behind a path
//! follower with an unreachable target speed (full throttle). Numerics as for the M113 (linearized implicit Euler,
//! dt = 0.5 ms, Barzilai-Borwein). With the Shafts engine and transmission the torque converter stalls the engine and
//! the vehicle stays below 0.5 m/s: the model check says so.
//!
//! Independent physical checks from Chrono's Marder template parameters (`Marder_EngineSimpleMap` idle-ramp torque
//! 600–700 N·m below 702 rpm, peak map power 528.2 kW at 2195 rpm; `Marder_AutomaticTransmissionSimpleMap` 1st gear
//! `r_1 = 0.1708`; `Marder_SimpleDriveline` ratio 1.0; `Marder_SprocketSinglePin::m_gear_RA = 0.275 m`):
//! * Kinetic energy upper bound: `0.5 * m_chassis * v(3 s)^2 < P_eng_max * 3 s`.
//! * Low-rpm 1st-gear tractive-force upper bound: at `v ≈ 1.1 m/s`, `ω_eng = (v / R_s) / r_1 ≈ 224 rpm < 702 rpm`,
//!   so `T_eng ≤ 700 N·m`, `F_trac ≤ 700 / (0.1708 * 0.275) = 14.90 kN`, giving `v(3 s) < (F_trac / m_chassis) * 3 s
//!   = 1.79 m/s`. With total mass ~33 t and mid-ramp torque ~630 N·m, lossless acceleration is `a ≈ 0.406 m/s²`,
//!   predicting `v ≈ 1.40 m/s` and `dx ≈ 2.16 m` over the `3.0 s` gentle-contact start from `z = 0.79 m`.
//! * Kinematic consistency: displacement equals `∫ v dt` (3 %) and straight-line stability.
//! * Regression guard (origin: Chrono::Vehicle Marder template baseline run on rigid ground with SMC contact,
//!   e = 0.10, `BrakeType::SHAFTS`, dt = 0.5 ms, `init_pos z = 0.79 m`, default tracked-vehicle VI cap = 150:
//!   2.16 m and 1.40 m/s at 3 s; 3 % tolerances (measured −0.1 % and +0.04 %) cover track-shoe contact and rolling losses).
//!
//! Only the energy and tractive-force bounds and the kinematic consistency are physics-based (the bounds are upper
//! bounds, so a model with too little traction still passes them); the pinned speed and distance are regression
//! guards of this model, not a validation against measured acceleration.

use crate::common::*;

#[test]
fn marder_acceleration() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let mut bld = B::new("Marder acceleration", "");
    let row = ("vehicle_tracked", "model", "Marder");
    let v = bld.add(
        row.0,
        "Marder",
        300.0,
        100.0,
        &[
            (row.1, ch(row.2)),
            ("engine", ch("Simple map")),
            ("transmission", ch("Automatic (simple map)")),
            ("brake", ch("Shafts")),
            ("init_pos", v3(0.0, 0.0, 0.79)),
        ],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Ground",
        100.0,
        250.0,
        &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(40.0))],
    );
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[
            ("type", ch("Path follower")),
            ("path", ch("Straight line")),
            ("path_length", n(200.0)),
            ("speed", f(FnSpec::Const { v: 1000.0 })),
        ],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.t_end = 3.0;
    p.study.dt = 5e-4;
    p.study.out_dt = 0.005;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    let r = run(&p, 0);
    let x = channel(&r, "Marder", "position x");
    let y = channel(&r, "Marder", "position y");
    let yaw = channel(&r, "Marder", "yaw");
    let speed = channel(&r, "Marder", "speed");
    let at = |t: f64| r.time.iter().position(|v| *v >= t - 1e-9).unwrap();
    let dx = x.last().unwrap() - x[0];
    let v3s = speed[at(3.0)];

    // Independent physical energy and low-rpm 1st-gear tractive-force bounds from Chrono's Marder template parameters
    let m_chassis = 25_000.0_f64;
    let p_eng_max = 2298.0 * (2195.0 * std::f64::consts::PI / 30.0); // peak map power at 2195 rpm (~528.2 kW)
    let a_max_low_rpm = (700.0 / (0.1708 * 0.275)) / m_chassis; // 700 N·m idle-ramp ceiling below 702 rpm
    assert!(0.5 * m_chassis * v3s * v3s < p_eng_max * 3.0, "kinetic energy at 3 s exceeds engine power bound");
    assert!(
        v3s > 0.0 && v3s < a_max_low_rpm * 3.0,
        "v(3 s) = {v3s} m/s exceeds low-rpm tractive bound {}",
        a_max_low_rpm * 3.0
    );
    assert!(
        dx > 0.0 && dx < 0.5 * a_max_low_rpm * 9.0,
        "dx = {dx} m exceeds low-rpm tractive bound {}",
        0.5 * a_max_low_rpm * 9.0
    );

    // Regression guard (origin: Chrono::Vehicle Marder template baseline run on rigid ground after upstream
    // e = 0.10, `SHAFTS` brake, and released-clutch fixes; gentle contact z = 0.79 m, dt = 5e-4, BB cap = 150)
    crate::common::measure("dx", dx, 2.16);
    crate::common::measure("v3", v3s, 1.40);
    assert!(rel(dx, 2.16) < 0.03, "distance {dx} m vs regression-guard baseline 2.16 m");
    assert!(rel(v3s, 1.40) < 0.03, "speed at 3 s {v3s} m/s vs regression-guard baseline 1.40 m/s");
    assert!(speed[at(3.0)] > speed[at(1.0)], "speed {} -> {}", speed[at(1.0)], speed[at(3.0)]);
    // kinematic consistency: displacement equals integral of forward speed
    let dx_int: f64 =
        r.time.windows(2).zip(speed.windows(2)).map(|(tw, vw)| 0.5 * (vw[0] + vw[1]) * (tw[1] - tw[0])).sum();
    assert!(rel(dx, dx_int) < 0.03, "distance {dx} m vs integral of speed {dx_int} m");
    let drift = y.iter().fold(0.0f64, |m, v| m.max((v - y[0]).abs()));
    assert!(drift < 0.08, "lateral drift {drift} m");
    // Chrono's Marder track assembly is physically asymmetric (77 left vs 78 right shoes, +0.1 m right
    // suspension stagger) and has no braked differential steering (simple open driveline), producing a
    // brief ~0.025 rad open-loop yaw swing during track engagement before recovering to ~0.012 rad at 3 s.
    let turn_peak = yaw.iter().fold(0.0f64, |m, v| m.max((v - yaw[0]).abs()));
    let turn_final = (yaw.last().unwrap() - yaw[0]).abs();
    assert!(turn_peak < 0.03, "peak heading excursion {turn_peak} rad");
    assert!(turn_final < 0.02, "final heading change {turn_final} rad");
}
