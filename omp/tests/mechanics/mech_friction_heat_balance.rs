//! Mechanical friction and mesh losses coupled two-way to lumped thermal nodes (`heat` interface).
//!
//! Physics verified:
//! 1. **Flywheel stop with `brake` wired to adiabatic `th_mass`**:
//!    - Flywheel inertia `J = 1.0 kg·m²`, initial speed `ω₀ = 40 rad/s` -> initial kinetic energy
//!      `E₀ = ½·J·ω₀² = 800 J`.
//!    - Constant braking torque `T_b = 80 N·m` -> stop time `t_stop = J·ω₀/T_b = 0.5 s`.
//!    - Energy balance: heat absorbed by `th_mass` (`C_th · (T_end − T₀)`) matches `½·J·ω₀² = 800 J`
//!      to coupling order (< 1 % at `dt = 2 ms`).
//!    - Step-halving convergence: halving `dt` from `4 ms` to `2 ms` reduces the energy error by ~2×
//!      (first-order staggered coupling convergence).
//! 2. **Thermal fade back-coupling (reverse direction)**:
//!    - With `fade_tc = −0.004 /K` (`fade_t_ref = 300 K`, `fade_min = 0.2`), heating of the brake
//!      disc visibly lowers braking torque during deceleration and extends stop time beyond `0.5 s`,
//!      while total absorbed thermal energy once stopped still equals `½·J·ω₀² = 800 J`.
//! 3. **Gear efficiency dissipation (`gear` with `eta = 0.90`) -> adiabatic `th_mass`**:
//!    - `P_loss = (1 − η)·|P_mech|` heats the wired `th_mass` at the expected rate.

use crate::common::*;
use omp::model::LinearSolver;

fn build_flywheel_brake(dt: f64, t_end: f64, fade_tc: f64) -> Project {
    let (j, w0, tb, c_th, t0_k) = (1.0, 40.0, 80.0, 10.0, 300.0);
    let mut bld = B::new("flywheel_brake_heat", "");
    let sh = bld.add("shaft", "Flywheel", 0.0, 0.0, &[("inertia", n(j)), ("speed0", n(w0))]);
    let br = bld.add(
        "brake",
        "Brake",
        150.0,
        0.0,
        &[
            ("tmax", n(tb)),
            ("modulation", f(FnSpec::Const { v: 1.0 })),
            ("fade_tc", n(fade_tc)),
            ("fade_t_ref", n(t0_k)),
            ("fade_min", n(0.2)),
        ],
    );
    let disc = bld.add("th_mass", "BrakeDisc", 150.0, 150.0, &[("c", n(c_th)), ("T0", n(t0_k))]);

    bld.con(br, "shaft", sh, "shaft");
    bld.con(br, "heat", disc, "node");

    let mut p = bld.p;
    p.study.solver = Some(LinearSolver::BarzilaiBorwein);
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p
}

fn stop_time(r: &CaseResult) -> f64 {
    let w = channel(r, "Flywheel", "speed");
    r.time
        .iter()
        .zip(w.iter())
        .find(|(_, wi)| wi.abs() < 0.05)
        .map(|(t, _)| *t)
        .expect("flywheel never stopped")
}

#[test]
fn flywheel_brake_heat_balance_fade_and_step_halving() {
    let e0 = 0.5 * 1.0 * 40.0 * 40.0; // 800 J
    let c_th = 10.0;
    let t0_k = 300.0;

    // 1. Constant-torque stop at two step sizes for energy balance + ~2x step-halving convergence.
    let r_coarse = run(&build_flywheel_brake(4e-3, 0.7, 0.0), 0);
    let r_fine = run(&build_flywheel_brake(2e-3, 0.7, 0.0), 0);

    let e_coarse = c_th * (last(&r_coarse, "BrakeDisc", "temperature") - t0_k);
    let e_fine = c_th * (last(&r_fine, "BrakeDisc", "temperature") - t0_k);
    let err_coarse = (e_coarse - e0).abs();
    let err_fine = (e_fine - e0).abs();

    assert_abs_below(last(&r_fine, "Flywheel", "speed"), 0.0, 1e-3, "flywheel must come to rest");
    assert_rel_close(e_fine, e0, 0.01, "brake thermal mass energy vs ½·J·ω₀² (fine)");
    assert_rel_close(e_coarse, e0, 0.02, "brake thermal mass energy vs ½·J·ω₀² (coarse)");

    let ratio = err_coarse / err_fine.max(1e-12);
    assert!(
        (1.5..2.8).contains(&ratio),
        "step-halving energy error must drop by ~2x: err_coarse={err_coarse:.4} J, err_fine={err_fine:.4} J, ratio={ratio:.2}"
    );

    // 2. Thermal fade back-coupling: rising disc temperature reduces braking torque & extends stop time.
    let r_fade = run(&build_flywheel_brake(2e-3, 1.0, -0.004), 0);
    let t_stop_nom = stop_time(&r_fine);
    let t_stop_fade = stop_time(&r_fade);
    assert!(
        t_stop_fade > t_stop_nom + 0.06,
        "thermal fade must visibly extend stop time: nominal={t_stop_nom:.4} s, faded={t_stop_fade:.4} s"
    );

    // Braking torque at t = 0.4 s (while still slipping and hot) must be visibly below nominal 80 N·m.
    let k_mid = r_fade.time.iter().position(|t| *t >= 0.4 - 1e-9).unwrap();
    let tq_fade = channel(&r_fade, "Brake", "transmitted torque")[k_mid].abs();
    assert!(
        tq_fade < 72.0,
        "faded braking torque at 0.4 s must drop well below 80 N·m: got {tq_fade:.2} N·m"
    );

    // Energy conservation STILL holds once the faded brake stops the flywheel.
    assert_abs_below(last(&r_fade, "Flywheel", "speed"), 0.0, 1e-3, "faded brake must still stop flywheel within 1 s");
    let e_fade = c_th * (last(&r_fade, "BrakeDisc", "temperature") - t0_k);
    assert_rel_close(e_fade, e0, 0.015, "faded brake thermal mass energy vs ½·J·ω₀²");
}

#[test]
fn gear_mesh_efficiency_loss_heats_thermal_node() {
    let (w_in, ratio, t_load, eta, c_th, t0_k) = (100.0, -0.5, 20.0, 0.90, 20.0, 300.0);
    let mut bld = B::new("gear_mesh_heat", "");
    let s_in = bld.add("shaft", "InShaft", 0.0, 0.0, &[("inertia", n(0.1)), ("speed0", n(w_in))]);
    let s_out = bld.add("shaft", "OutShaft", 300.0, 0.0, &[("inertia", n(0.1)), ("speed0", n(ratio * w_in))]);
    let mot = bld.add(
        "motor_speed",
        "Drive",
        -150.0,
        0.0,
        &[("speed", f(FnSpec::Const { v: w_in }))],
    );
    let gear = bld.add("gear", "Gear", 150.0, 0.0, &[("ratio", n(ratio)), ("eta", n(eta))]);
    // Output shaft rotates at ratio*w_in = -50 rad/s, so +20 N·m resists rotation (1000 W load).
    let load = bld.add("torque_source", "Load", 450.0, 0.0, &[("torque", f(FnSpec::Const { v: t_load }))]);
    let oil = bld.add("th_mass", "GearOil", 150.0, 150.0, &[("c", n(c_th)), ("T0", n(t0_k))]);

    bld.con(mot, "out", s_in, "shaft");
    bld.con(gear, "in", s_in, "shaft");
    bld.con(gear, "out", s_out, "shaft");
    bld.con(load, "out", s_out, "shaft");
    bld.con(gear, "heat", oil, "node");

    let mut p = bld.p;
    p.study.t_end = 0.5;
    p.study.dt = 1e-3;
    p.study.out_dt = 2e-3;
    let r = run(&p, 0);

    // Transmitted power P_mech = |t_load * w_out| = 20 * 50 = 1000 W -> mesh loss = (1 - 0.90) * 1000 = 100 W.
    let p_loss_expected = (1.0 - eta) * (t_load * (ratio * w_in).abs());
    let e_expected = p_loss_expected * p.study.t_end;
    let e_oil = c_th * (last(&r, "GearOil", "temperature") - t0_k);
    assert_rel_close(e_oil, e_expected, 0.02, "gear mesh loss absorbed by oil thermal mass");
}
