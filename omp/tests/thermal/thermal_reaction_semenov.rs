//! Exothermic reaction (Arrhenius kinetics) on a thermal mass cooled by convection: Semenov's thermal explosion.
//! Critical cooling conductance G_c = e·Q·k(T0)·T_a/T0² (k = A·exp(−T_a/T), T_a = E_a/R, negligible consumption;
//! Frank-Kamenetskii, *Diffusion and Heat Transfer in Chemical Kinetics*, 1969):
//! at G = 0.5·G_c the mass runs away and the reactant burns out (heat released = Q), at G = 2·G_c it stays within
//! a few T0²/T_a of the coolant temperature.
//! First-law energy conservation: Q_rx(t) - Q_conv(t) = C·(T(t) - T0) holds at every output frame to
//! Newton tolerance (< 1e-5·Q) using the solver's exact step-integrated `heat transferred` channel, and is
//! cross-checked against independent trapezoidal quadrature of `Cooling | heat flow` on the out_dt = 1 s grid.

use crate::common::*;

const T0: f64 = 500.0;
const Q: f64 = 2000.0;
const EA: f64 = 100.0; // kJ/mol
const C_MASS: f64 = 1.0; // J/K

fn model(g: f64) -> Project {
    let ta = EA * 1000.0 / 8.314462618;
    let a = 1e-4 / (-ta / T0).exp(); // k(T0) = 1e-4 1/s
    let mut b = B::new("Semenov", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(C_MASS)), ("T0", n(T0))]);
    let rx = b.add(
        "th_reaction",
        "Reaction",
        100.0,
        0.0,
        &[("q_total", n(Q)), ("a", n(a)), ("ea", n(EA)), ("order", n(1.0))],
    );
    let cv = b.add(
        "th_convection",
        "Cooling",
        200.0,
        0.0,
        &[("h", n(g)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: T0 }))],
    );
    b.con(rx, "node", m, "node");
    b.con(cv, "surface", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1500.0;
    p.study.dt = 0.05;
    p.study.out_dt = 1.0;
    p
}

fn check_energy_balance(r: &CaseResult, trap_tol: f64, label: &str) {
    let temp = channel(r, "Mass", "temperature");
    let q_rel = channel(r, "Reaction", "heat released");
    let q_trans = channel(r, "Cooling", "heat transferred");
    let mut max_err = 0.0_f64;
    for i in 0..r.time.len() {
        let lhs = q_rel[i] - q_trans[i];
        let rhs = C_MASS * (temp[i] - T0);
        max_err = max_err.max((lhs - rhs).abs());
    }
    assert!(
        max_err < 1e-5 * Q,
        "{label}: max pointwise first-law residual |(Q_rx - Q_conv) - C*(T - T0)| = {max_err:.3e} J (limit {:.3e} J)",
        1e-5 * Q
    );

    // Independent cross-check via trapezoidal quadrature of instantaneous Cooling | heat flow on out_dt = 1 s grid
    let q_cool = channel(r, "Cooling", "heat flow");
    let q_conv_trap: f64 =
        r.time.windows(2).zip(q_cool.windows(2)).map(|(tw, qw)| 0.5 * (qw[0] + qw[1]) * (tw[1] - tw[0])).sum();
    let stored_end = C_MASS * (*temp.last().unwrap() - T0);
    let q_rel_end = *q_rel.last().unwrap();
    assert_rel_below(
        q_conv_trap + stored_end,
        q_rel_end,
        trap_tol,
        &format!(
            "{label}: trapezoid 1st law: convected {q_conv_trap:.4} J + stored {stored_end:.4} J, limit {trap_tol}"
        ),
    );
}

#[test]
fn semenov_ignition_and_extinction() {
    let ta = EA * 1000.0 / 8.314462618;
    let gc = std::f64::consts::E * Q * 1e-4 * ta / (T0 * T0);
    // supercritical: runaway, burnout, all the heat released
    let r = run(&model(0.5 * gc), 0);
    let tmax = channel(&r, "Mass", "temperature").iter().cloned().fold(0.0, f64::max);
    assert!(tmax > T0 + 300.0, "no ignition: peak {tmax} K");
    let x = last(&r, "Reaction", "conversion");
    assert!(x > 0.99, "conversion {x}");
    assert_rel_below(last(&r, "Reaction", "heat released"), Q * x, 1e-6, "heat released vs Q x conversion");
    let t_end = last(&r, "Mass", "temperature");
    assert!((t_end - T0).abs() < 0.1, "end temperature {t_end} K vs T0 {T0} K");
    // Exact pointwise first-law closure (< 1e-5*Q) + out_dt=1 s trapezoid cross-check (< 1% over sharp runaway spike)
    check_energy_balance(&r, 0.01, "supercritical");

    // subcritical: slow reaction close to the coolant temperature
    let r = run(&model(2.0 * gc), 0);
    let tmax = channel(&r, "Mass", "temperature").iter().cloned().fold(0.0, f64::max);
    assert!(tmax < T0 + 2.0 * T0 * T0 / ta, "runaway at G = 2 G_c: peak {tmax} K");
    // Exact pointwise first-law closure (< 1e-5*Q) + smooth out_dt=1 s trapezoid cross-check (< 0.1%)
    check_energy_balance(&r, 1e-3, "subcritical");
}
