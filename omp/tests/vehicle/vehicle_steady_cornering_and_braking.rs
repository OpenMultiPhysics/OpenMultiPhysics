//! Steady-state cornering and straight-line braking validation for a wheeled vehicle (Sedan, TMeasy tires):
//!
//! 1. Steady-state cornering on a circle of radius R = 30 m at target speed v = 13 m/s:
//!    * Centripetal acceleration a_y = v² / R = 13² / 30 = 5.633 m/s² (0.574 g) within 3 %.
//!    * Steady yaw rate r = v / R = 13 / 30 = 0.4333 rad/s within 3 %.
//!    * Lateral force balance: sum(F_y) = m · a_y within 3 %, with m = sum(F_z) / g (≈ 1679 kg),
//!      and outer wheels carry strictly more vertical load than inner wheels (lateral weight transfer).
//! 2. Straight-line braking from v0 = 13 m/s on flat rigid ground (friction μ = 0.9, Simple brakes at
//!    pedal 0.22, well below rear wheel lockup):
//!    * Newton's 2nd law: mean kinematic deceleration a = (v_a − v_b) / (t_b − t_a) equals
//!      −mean(sum F_x) / m within 5 % and stays strictly below the tire-road friction limit μ g.
//!    * Braking kinematics: stopping distance over the braking interval matches (v_a² − v_b²) / (2 a)
//!      within 3 %, total stopping distance exceeds the friction minimum v0² / (2 μ g), wheels stay
//!      in the linear non-lockup regime (longitudinal slip > -0.3 above 2 m/s, below the peak-force slip of the TMeasy tire of about 0.1 to 0.2; lockup is -1), and the vehicle stops
//!      straight (|y| < 0.1 m, |yaw| < 0.02 rad).

use crate::common::*;

const WHEELS: [&str; 4] = ["wheel 1L", "wheel 1R", "wheel 2L", "wheel 2R"];

#[test]
fn sedan_steady_state_cornering_lateral_acceleration() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let (radius, target_v) = (30.0f64, 13.0f64);
    let mut bld = B::new("Sedan steady cornering", "");
    let v = bld.add(
        "vehicle_wheeled",
        "Sedan",
        360.0,
        200.0,
        &[
            ("model", ch("Sedan")),
            ("tire", ch("TMeasy")),
            ("init_pos", v3(0.0, 0.0, 0.22)),
            ("init_speed", n(target_v)),
        ],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Road",
        200.0,
        380.0,
        &[("type", ch("Flat rigid")), ("length", n(200.0)), ("width", n(200.0))],
    );
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        520.0,
        380.0,
        &[
            ("type", ch("Path follower")),
            ("path", ch("Circle")),
            ("radius", n(radius)),
            ("path_length", n(20.0)),
            ("speed", f(FnSpec::Const { v: target_v })),
        ],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let s = &mut bld.p.study;
    s.t_end = 10.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;

    let r = run(&bld.p, 0);
    let sel: Vec<usize> = (0..r.time.len()).filter(|&i| r.time[i] >= 5.0).collect();
    let mean_of = |ch: &[f64]| sel.iter().map(|&i| ch[i]).sum::<f64>() / sel.len() as f64;

    let speed = channel(&r, "Sedan", "speed");
    let ay = channel(&r, "Sedan", "lateral acceleration");
    let yaw_rate = channel(&r, "Sedan", "yaw rate");

    let v_mean = mean_of(&speed);
    let ay_mean = mean_of(&ay);
    let yr_mean = mean_of(&yaw_rate);
    let ay_exact = target_v * target_v / radius;
    let yr_exact = target_v / radius;

    assert!(rel(v_mean, target_v) < 0.02, "steady speed {v_mean} m/s vs target {target_v} m/s");
    assert!(rel(ay_mean.abs(), ay_exact) < 0.03, "lateral acceleration {ay_mean} m/s² vs v²/R = {ay_exact} m/s²");
    assert!(rel(yr_mean.abs(), yr_exact) < 0.03, "yaw rate {yr_mean} rad/s vs v/R = {yr_exact} rad/s");
    // kinematic consistency a_y == v * yaw_rate
    assert!(rel(ay_mean.abs(), (v_mean * yr_mean).abs()) < 0.02, "a_y {ay_mean} vs v·r {}", v_mean * yr_mean);

    // lateral force balance sum(Fy) == m * a_y and lateral load transfer to the outer wheels
    let fy: Vec<Vec<f64>> = WHEELS.iter().map(|w| channel(&r, "Sedan", &format!("{w} tire force Fy"))).collect();
    let fz: Vec<Vec<f64>> = WHEELS.iter().map(|w| channel(&r, "Sedan", &format!("{w} tire force Fz"))).collect();
    let fy_sum: f64 = sel.iter().map(|&i| fy.iter().map(|c| c[i]).sum::<f64>()).sum::<f64>() / sel.len() as f64;
    let fz_sum: f64 = sel.iter().map(|&i| fz.iter().map(|c| c[i]).sum::<f64>()).sum::<f64>() / sel.len() as f64;
    let mass = fz_sum / 9.81;
    assert!(rel(fy_sum.abs(), mass * ay_mean.abs()) < 0.03, "sum Fy {fy_sum} N vs m·a_y {} N", mass * ay_mean);

    let fz_left = mean_of(&fz[0]) + mean_of(&fz[2]);
    let fz_right = mean_of(&fz[1]) + mean_of(&fz[3]);
    // left turn (+yaw_rate) transfers vertical load to the right (outer) wheels
    assert!(
        fz_right > fz_left + 1500.0,
        "expected lateral weight transfer to outer wheels: R {fz_right} N vs L {fz_left} N"
    );
}

#[test]
fn sedan_straight_line_braking_deceleration_and_stopping_distance() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let (v_init, mu, g) = (13.0f64, 0.9f64, 9.81f64);
    let mut bld = B::new("Sedan straight braking", "");
    let v = bld.add(
        "vehicle_wheeled",
        "Sedan",
        360.0,
        200.0,
        &[
            ("model", ch("Sedan")),
            ("tire", ch("TMeasy")),
            ("brake", ch("Simple")),
            ("cd", n(0.0)),
            ("init_pos", v3(0.0, 0.0, 0.22)),
            ("init_speed", n(v_init)),
        ],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Road",
        200.0,
        380.0,
        &[("type", ch("Flat rigid")), ("length", n(200.0)), ("width", n(40.0)), ("friction", n(mu))],
    );
    // 0.22 brake pedal (440 N·m per wheel) yields ~3.35 m/s² (~0.34 g), keeping rear wheels well below lockup
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        520.0,
        380.0,
        &[
            ("type", ch("Open-loop inputs")),
            ("throttle", f(FnSpec::Const { v: 0.0 })),
            ("steering", f(FnSpec::Const { v: 0.0 })),
            ("braking", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 0.6, y1: 0.22 })),
        ],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let s = &mut bld.p.study;
    s.t_end = 5.5;
    // Explicit ChTMeasyTire wheel-slip coupling needs dt = 5e-4 s during low-speed braking
    // (at dt = 2e-3 s the eigenvalue R_eff^2 * dFx0 / (I_y * v) * dt causes slip oscillation below ~9 m/s).
    s.dt = 5e-4;
    s.out_dt = 0.02;
    s.solver_qr = true;

    let r = run(&bld.p, 0);
    let x = channel(&r, "Sedan", "position x");
    let y = channel(&r, "Sedan", "position y");
    let yaw = channel(&r, "Sedan", "yaw");
    let speed = channel(&r, "Sedan", "speed");
    let fx: Vec<Vec<f64>> = WHEELS.iter().map(|w| channel(&r, "Sedan", &format!("{w} tire force Fx"))).collect();
    let fz: Vec<Vec<f64>> = WHEELS.iter().map(|w| channel(&r, "Sedan", &format!("{w} tire force Fz"))).collect();

    // stops cleanly in a straight line
    let v_end = *speed.last().unwrap();
    assert!(v_end < 0.15, "vehicle did not stop: end speed {v_end} m/s");
    let drift = y.iter().fold(0.0f64, |m, v| m.max((v - y[0]).abs()));
    let turn = yaw.iter().fold(0.0f64, |m, v| m.max((v - yaw[0]).abs()));
    assert!(drift < 0.10, "braking lateral drift {drift} m");
    assert!(turn < 0.02, "braking yaw drift {turn} rad");

    // evaluate steady braking window after full pedal application (t >= 0.7 s) while v > 1.5 m/s
    let ia = r.time.iter().position(|&ti| ti >= 0.7 - 1e-9).unwrap();
    let ib = (ia + 1..r.time.len()).find(|&i| speed[i] <= 1.5).expect("vehicle must slow below 1.5 m/s");
    let (ta, tb) = (r.time[ia], r.time[ib]);
    let (va, vb) = (speed[ia], speed[ib]);
    let dx_win = x[ib] - x[ia];
    let a_kin = (va - vb) / (tb - ta);

    // static vehicle mass from vertical tire loads, and longitudinal tire force balance (Newton's 2nd law)
    let fz_mean: f64 = (ia..=ib).map(|i| fz.iter().map(|c| c[i]).sum::<f64>()).sum::<f64>() / (ib - ia + 1) as f64;
    let fx_mean: f64 = (ia..=ib).map(|i| fx.iter().map(|c| c[i]).sum::<f64>()).sum::<f64>() / (ib - ia + 1) as f64;
    let mass = fz_mean / g;
    let a_force = -fx_mean / mass;

    assert!(a_kin > 2.5 && a_kin < mu * g, "braking deceleration {a_kin} m/s² out of physical range (2.5..{})", mu * g);
    assert!(rel(a_kin, a_force) < 0.05, "Newton 2nd law: kinematic decel {a_kin} m/s² vs -sum(Fx)/m = {a_force} m/s²");

    // constant-deceleration stopping-distance kinematics: dx == (va^2 - vb^2) / (2 a_kin)
    let dx_kin = (va * va - vb * vb) / (2.0 * a_kin);
    assert!(rel(dx_win, dx_kin) < 0.03, "braking window distance {dx_win} m vs (va²-vb²)/(2a) = {dx_kin} m");

    // total stopping distance from brake onset (t = 0.5 s) respects friction lower bound v_onset^2 / (2 mu g)
    let i_on = r.time.iter().position(|&ti| ti >= 0.5 - 1e-9).unwrap();
    let i_stop = (i_on..r.time.len()).find(|&i| speed[i] <= 0.2).unwrap_or(r.time.len() - 1);
    let d_stop = x[i_stop] - x[i_on];
    let d_min_fric = speed[i_on].powi(2) / (2.0 * mu * g);
    assert!(d_stop > d_min_fric, "stopping distance {d_stop} m violates friction limit {d_min_fric} m");
    // expected ~23..30 m for 0.22 pedal (~3.35 m/s²) plus 0.1 s ramp-in
    assert!((20.0..=32.0).contains(&d_stop), "stopping distance {d_stop} m outside expected 20..32 m");

    // Forward weight transfer during braking relative to settled static axle loads (t >= 5.0 s, after stop):
    // Sedan has a slightly rear-biased static distribution (~8062 N front, ~8400 N rear), wheelbase L = 2.776 m,
    // and CG height h ≈ z_chassis + 0.20 m ≈ 0.40 m, so pitch equilibrium predicts ΔFz = m·a·h/L ≈ 800 N.
    let z_pos = channel(&r, "Sedan", "position z");
    let i_rest = r.time.iter().position(|&ti| ti >= 5.0 - 1e-9).unwrap();
    let n_rest = (r.time.len() - i_rest) as f64;
    let fz_front_static: f64 = (i_rest..r.time.len()).map(|i| fz[0][i] + fz[1][i]).sum::<f64>() / n_rest;
    let fz_rear_static: f64 = (i_rest..r.time.len()).map(|i| fz[2][i] + fz[3][i]).sum::<f64>() / n_rest;
    let fz_front_brake: f64 = (ia..=ib).map(|i| fz[0][i] + fz[1][i]).sum::<f64>() / (ib - ia + 1) as f64;
    let fz_rear_brake: f64 = (ia..=ib).map(|i| fz[2][i] + fz[3][i]).sum::<f64>() / (ib - ia + 1) as f64;
    let dfz_front = fz_front_brake - fz_front_static;
    let dfz_rear = fz_rear_static - fz_rear_brake;
    let z_brake: f64 = (ia..=ib).map(|i| z_pos[i]).sum::<f64>() / (ib - ia + 1) as f64;
    let dfz_pitch = mass * a_kin * (z_brake + 0.20) / 2.776;
    assert!(
        dfz_front > 700.0 && dfz_rear > 700.0,
        "expected forward weight transfer > 700 N: ΔFz_front {dfz_front:.1} N, ΔFz_rear {dfz_rear:.1} N (static F/R {fz_front_static:.1}/{fz_rear_static:.1} N, brake {fz_front_brake:.1}/{fz_rear_brake:.1} N)"
    );
    assert!(
        rel(dfz_front, dfz_rear) < 0.15,
        "vertical equilibrium of weight transfer: ΔFz_front {dfz_front:.1} N vs ΔFz_rear {dfz_rear:.1} N"
    );
    assert!(
        rel(dfz_front, dfz_pitch) < 0.15,
        "pitch equilibrium weight transfer: ΔFz_front {dfz_front:.1} N vs m·a·h/L = {dfz_pitch:.1} N"
    );

    // wheels stay in the linear slip regime (far from lockup, -1.0) during moderate braking above 2 m/s
    for w in WHEELS {
        let slip = channel(&r, "Sedan", &format!("{w} longitudinal slip"));
        let min_slip = (ia..=ib).filter(|&i| speed[i] > 2.0).map(|i| slip[i]).fold(0.0f64, f64::min);
        crate::common::measure(&format!("min_slip_{}", w.replace(' ', "_")), min_slip, f64::NAN);
        // 0.22 pedal braking needs F_x / dFx0 = (0.6 m a / 2) / (about 40 kN) = 0.04 to 0.1 of slip: well below the
        // peak-force slip, so the wheels stay in the linear (non-lockup) regime.
        assert!(min_slip > -0.3, "{w} left the linear slip regime during moderate braking: min slip {min_slip}");
    }
}
