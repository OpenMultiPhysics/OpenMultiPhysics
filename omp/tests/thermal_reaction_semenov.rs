//! Exothermic reaction (Arrhenius kinetics) on a thermal mass cooled by convection: Semenov's thermal explosion.
//! Critical cooling conductance G_c = e·Q·k(T0)·T_a/T0² (k = A·exp(−T_a/T), T_a = E_a/R, negligible consumption):
//! at G = 0.5·G_c the mass runs away and the reactant burns out (heat released = Q), at G = 2·G_c it stays within
//! a few T0²/T_a of the coolant temperature.

mod common;
use common::*;

const T0: f64 = 500.0;
const Q: f64 = 2000.0;
const EA: f64 = 100.0; // kJ/mol

fn model(g: f64) -> Project {
    let ta = EA * 1000.0 / 8.314462618;
    let a = 1e-4 / (-ta / T0).exp(); // k(T0) = 1e-4 1/s
    let mut b = B::new("Semenov", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(1.0)), ("T0", n(T0))]);
    let rx = b.add("th_reaction", "Reaction", 100.0, 0.0, &[("q_total", n(Q)), ("a", n(a)), ("ea", n(EA)), ("order", n(1.0))]);
    let cv = b.add("th_convection", "Cooling", 200.0, 0.0, &[("h", n(g)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: T0 }))]);
    b.con(rx, "node", m, "node");
    b.con(cv, "surface", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1500.0;
    p.study.dt = 0.05;
    p.study.out_dt = 1.0;
    p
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
    assert!(rel(last(&r, "Reaction", "heat released"), Q * x) < 1e-6);
    // energy: heat released = stored + convected (the mass ends near T0)
    let t_end = last(&r, "Mass", "temperature");
    assert!((t_end - T0).abs() < 5.0, "end temperature {t_end}");
    // subcritical: slow reaction close to the coolant temperature
    let r = run(&model(2.0 * gc), 0);
    let tmax = channel(&r, "Mass", "temperature").iter().cloned().fold(0.0, f64::max);
    assert!(tmax < T0 + 2.0 * T0 * T0 / ta, "runaway at G = 2 G_c: peak {tmax} K");
}
