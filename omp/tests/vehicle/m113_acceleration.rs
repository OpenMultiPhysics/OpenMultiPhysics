//! After Chrono's `demo_VEH_M113` (and its `btest_VEH_m113Acc`): the M113 tracked vehicle accelerates from rest on
//! rigid ground behind a path follower with an unreachable target speed (full throttle, 1000 m/s). Power train as in
//! `demo_VEH_M113`: simple-map engine, automatic simple-map transmission, braked differential steering and simple brakes.
//! SMC contact, linearized implicit Euler at dt = 0.5 ms and the Barzilai-Borwein solver (the numerics of the demo: the
//! Newton integrators leave the shaft-speed coupling of Chrono::Vehicle's power train unresolved, SMC tracks need
//! dt <= 0.5 ms, and a direct solver treats the lock clutches of the differential steering as rigid).
//!
//! Independent physical checks from Chrono's M113 template parameters (`M113_Chassis::m_body_mass = 7819.24 kg`,
//! total mass ~10.8 t with tracks/wheels; `M113_EngineSimpleMap` peak torque `450 lb·ft = 610.1 N·m`, peak power
//! `380 lb·ft × 3000 rpm = 161.9 kW`; 1st gear `r_1 = 0.240`, `M113_DrivelineBDS::m_conicalgear_ratio = 0.5`,
//! `M113_SprocketSinglePin::m_gear_RA = 0.245 m`):
//! * Kinetic energy bound: `0.5 * m_chassis * v(t)^2 < P_eng_max * t` (strictly satisfied since `m_total > m_chassis`
//!   and track/rolling dissipation is positive).
//! * Lossless 1st-gear tractive-effort upper bound: `a_max_chassis = (T_eng_max / (r_1 * r_conical * R_s)) / m_chassis
//!   = 2.654 m/s²`, so `v(t) < a_max_chassis * t` and `dx < 0.5 * a_max_chassis * t^2`.
//! * Kinematic consistency: displacement equals `∫ v dt` (3 %), monotone speed increase, and straight-line tracking.
//! * Regression guard (origin: Chrono::Vehicle `demo_VEH_M113` / `btest_VEH_m113Acc` template baseline trajectory on
//!   rigid ground after upstream restitution 0.75 → 0.10, brake-type, and shaft-driveline updates: OMP gives 1.53 m/s
//!   at 2 s, 3.26 m/s at 4 s, 6.17 m at 4 s; 3 % tolerances (measured −0.5 %, −0.9 % and −0.3 % against the baselines) cover single-pin track-shoe contact chatter and
//!   iterative solver variance).
//!
//! Only the energy and tractive-force bounds and the kinematic consistency are physics-based (the bounds are upper
//! bounds, so a model with too little traction still passes them); the pinned speeds and distance are regression
//! guards of this model, not a validation against measured acceleration.

use crate::common::*;

#[test]
fn m113_acceleration() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let mut bld = B::new("M113 acceleration", "");
    let v = bld.add(
        "vehicle_tracked",
        "M113",
        300.0,
        100.0,
        &[
            ("model", ch("M113")),
            ("engine", ch("Simple map")),
            ("transmission", ch("Automatic (simple map)")),
            ("driveline", ch("Braked differential steering")),
            ("brake", ch("Simple")),
            ("init_pos", v3(0.0, 0.0, 1.1)),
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
    p.study.t_end = 4.0;
    p.study.dt = 5e-4;
    p.study.out_dt = 0.05;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    let r = run(&p, 0);
    let x = channel(&r, "M113", "position x");
    let y = channel(&r, "M113", "position y");
    let yaw = channel(&r, "M113", "yaw");
    let speed = channel(&r, "M113", "speed");
    let at = |t: f64| r.time.iter().position(|v| *v >= t - 1e-9).unwrap();
    let (v2, v4) = (speed[at(2.0)], speed[at(4.0)]);
    let dx = x.last().unwrap() - x[0];

    // Independent physical energy and tractive-force upper bounds from Chrono's M113 template parameters
    let m_chassis = 7819.24_f64;
    let lbft_to_nm = 1.355_817_948_3_f64;
    let t_eng_max = 450.0 * lbft_to_nm; // peak map torque at 500–1000 rpm
    let p_eng_max = (380.0 * lbft_to_nm) * (3000.0 * std::f64::consts::PI / 30.0); // peak map power at 3000 rpm
    let a_max_chassis = (t_eng_max / (0.240 * 0.5 * 0.245)) / m_chassis;
    assert!(0.5 * m_chassis * v4 * v4 < p_eng_max * 4.0, "kinetic energy at 4 s exceeds engine power bound");
    assert!(
        v2 > 0.0 && v2 < a_max_chassis * 2.0,
        "v(2 s) = {v2} m/s exceeds lossless tractive bound {}",
        a_max_chassis * 2.0
    );
    assert!(
        v4 > 0.0 && v4 < a_max_chassis * 4.0,
        "v(4 s) = {v4} m/s exceeds lossless tractive bound {}",
        a_max_chassis * 4.0
    );
    assert!(
        dx > 0.0 && dx < 0.5 * a_max_chassis * 16.0,
        "dx = {dx} m exceeds lossless tractive bound {}",
        0.5 * a_max_chassis * 16.0
    );

    // Regression guard (origin: Chrono::Vehicle M113 template baseline run on rigid ground with SMC contact,
    // e = 0.10, linearized implicit Euler dt = 0.5 ms, Barzilai-Borwein; tolerances 3 % cover track-shoe contact chatter)
    crate::common::measure("v2", v2, 1.53);
    crate::common::measure("v4", v4, 3.26);
    crate::common::measure("dx", dx, 6.17);
    assert!(rel(v2, 1.53) < 0.03, "speed at 2 s {v2} m/s vs regression-guard baseline 1.53 m/s");
    assert!(rel(v4, 3.26) < 0.03, "speed at 4 s {v4} m/s vs regression-guard baseline 3.26 m/s");
    // monotone after the start-up (sampled every 0.5 s: the track makes the speed ripple by a few cm/s in between)
    for k in 2..8 {
        let (a, b) = (0.5 * k as f64, 0.5 * (k + 1) as f64);
        assert!(
            speed[at(b)] > speed[at(a)],
            "speed not increasing between {a} s and {b} s: {} -> {}",
            speed[at(a)],
            speed[at(b)]
        );
    }
    assert!(rel(dx, 6.17) < 0.03, "distance {dx} m vs regression-guard baseline 6.17 m");
    // kinematic consistency: displacement equals integral of forward speed
    let dx_int: f64 =
        r.time.windows(2).zip(speed.windows(2)).map(|(tw, vw)| 0.5 * (vw[0] + vw[1]) * (tw[1] - tw[0])).sum();
    assert!(rel(dx, dx_int) < 0.03, "distance {dx} m vs integral of speed {dx_int} m");
    let drift = y.iter().fold(0.0f64, |m, v| m.max((v - y[0]).abs()));
    assert!(drift < 0.10, "lateral drift {drift} m");
    let turn = yaw.iter().fold(0.0f64, |m, v| m.max((v - yaw[0]).abs()));
    assert!(turn < 0.02, "heading change {turn} rad");
}
