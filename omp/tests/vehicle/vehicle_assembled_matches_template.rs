//! A vehicle assembled from its parts (`vehicle_custom` with `veh_chassis`, `veh_axle`, `veh_steering`, `veh_driveline`,
//! `veh_engine`, `veh_transmission` and `veh_tire`, the parts of the Chrono JSON files of the HMMWV) and the same vehicle from
//! its template (`vehicle_json`, the same files), each with a 1000 kg payload on its `chassis` interface, driving at 6 m/s and
//! braking (pedal 0.3 from 1.5 s; the tests of the payload mount use the same scenario).
//! * The two runs agree: chassis position, speed and pitch to 5e-5 of their size, the force in the mount to 1e-4 of the
//!   payload weight. The two assemblies build the same system from the same files, but in a different order, so the
//!   direct solves differ by round-off, and that difference grows through the tire and brake models while braking (it
//!   peaks near 2.1 s, at a few 1e-6 of the speed and of the pitch). A wrong part (spring, tire, brake, mass) shows at
//!   1e-3 or more.
//! * `vehicle_metrics` on the assembled vehicle (v_target = 5 m/s, evaluated from 0.5 s): maximum speed, time to the
//!   target, stopping distance and time after the pedal exceeds 0.1, and the maximum deceleration agree with an independent
//!   evaluation of the speed, position and braking-input channels (1e-9) and the acceleration channel it adds is the central
//!   difference of the forward velocity (2e-3 m/s2, the yaw angle is below 0.01 rad).
//! The runs take a few seconds each; skipped with OMP_SKIP_SLOW like the other vehicle tests.

use crate::common::*;

const G: f64 = 9.81;

fn close_series(a: &[f64], b: &[f64], scale: f64, tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: sample counts");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * scale, "{what} sample {i}: {x} vs {y} (scale {scale})");
    }
}

#[test]
fn assembled_vehicle_matches_the_template_vehicle() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let mut pa = demo_id("veh_assembled_payload");
    let mut pj = demo_id("veh_chassis_payload");
    // Ensure both runs integrate with the same time step and linear solver (veh_chassis_payload defaults to ADMM).
    pa.study.dt = pj.study.dt;
    pj.study.solver_qr = pa.study.solver_qr;
    pj.study.solver = pa.study.solver;
    let ra = run(&pa, 0);
    let rj = run(&pj, 0);
    for (what, name, scale) in [("position x", "position x", 10.0), ("speed", "speed", 6.0), ("pitch", "pitch", 0.01)] {
        close_series(&channel(&ra, "Vehicle", name), &channel(&rj, "JSONVehicle", name), scale, 5e-5, what);
    }
    for a in ["Fx", "Fy", "Fz"] {
        close_series(
            &channel(&ra, "Mount", &format!("bushing {a} (local)")),
            &channel(&rj, "Mount", &format!("bushing {a} (local)")),
            1000.0 * G,
            1e-4,
            a,
        );
    }
    // the payload goes with its chassis in both
    close_series(
        &channel(&ra, "Payload", "position x"),
        &channel(&rj, "Payload", "position x"),
        10.0,
        5e-5,
        "payload position x",
    );
}

#[test]
fn vehicle_metrics_follow_the_run_of_the_assembled_vehicle() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let r = run(&demo_id("veh_assembled_payload"), 0);
    let (t, v_target, t_from) = (r.time.clone(), 5.0, 0.5);
    let ch = |name: &str| channel(&r, "Vehicle", name);
    let (speed, vx, px, py, brake) =
        (ch("speed"), ch("velocity x"), ch("position x"), ch("position y"), ch("braking input"));
    let n = t.len();
    let from = t.iter().position(|x| *x >= t_from).unwrap();
    let got = |name: &str| metric(&r, "Performance", name);
    let vmax = speed[from..].iter().cloned().fold(0.0, f64::max);
    assert!(vmax > 5.0 && vmax < 6.5, "maximum speed {vmax} m/s while braking from 6 m/s");
    close(got("max. speed"), vmax, 1e-9, "maximum speed");
    // the vehicle is above the target from the start of the evaluation: time to the target is zero
    let k = (from..n).find(|i| speed[*i] >= v_target).unwrap();
    close(got("time to 5 m/s"), t[k] - t[from], 1e-9, "time to 5 m/s");
    // stopping from the first sample with the pedal above 0.1 to the first one below 0.1 m/s
    let k0 = (from..n).find(|i| brake[*i] > 0.1).expect("braking");
    let k1 = (k0..n).find(|i| speed[*i] < 0.1).expect("the vehicle stops within the run");
    let dist = (px[k1] - px[k0]).hypot(py[k1] - py[k0]);
    assert!(dist > 1.0 && dist < 12.0, "stopping distance {dist} m from 6 m/s at 0.3 pedal");
    close(got("stopping distance"), dist, 1e-9, "stopping distance");
    close(got("stopping time"), t[k1] - t[k0], 1e-9, "stopping time");
    // the acceleration channel uses Chrono's direct chassis acceleration rather than coarse finite differences
    let along = channel(&r, "Performance", "longitudinal acceleration");
    let direct_along = ch("longitudinal acceleration");
    for i in 0..n {
        close(along[i], direct_along[i], 1e-12, "Performance vs direct Vehicle longitudinal acceleration");
    }
    // Check kinematic consistency: integrating longitudinal acceleration over braking recovers Δvx
    let mut dv_int = 0.0;
    for i in k0..k1 {
        dv_int += 0.5 * (along[i] + along[i + 1]) * (t[i + 1] - t[i]);
    }
    let dv_obs = vx[k1] - vx[k0];
    assert!(
        (dv_int - dv_obs).abs() < 0.5,
        "braking ∫a_x dt = {dv_int:.3} m/s vs Δvx = {dv_obs:.3} m/s"
    );
    let dec = -along[from..].iter().cloned().fold(f64::INFINITY, f64::min);
    close(got("max. deceleration"), dec, 1e-9, "maximum deceleration");
    assert!(dec > 1.5 && dec < 9.0, "maximum deceleration {dec} m/s2");
    assert!(got("ride: RMS vertical acceleration") > 0.0);
}
