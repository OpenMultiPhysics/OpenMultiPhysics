//! Reactor Time History ↔ thermal network through the heat interface: a closed constant-volume reactor of air (800 K,
//! 5 bar, 1 L; the h2o2 mechanism has no reaction between O2 and N2 at this state, so the composition is frozen)
//! exchanges heat h·A·(T_w − T) with a Thermal Mass C at 300 K. The isolated pair conserves energy,
//!     m·u(T_g0) + C·T_w0 = m·u(T_f) + C·T_f,
//! so both settle at the common T_f; at every instant the heat the gas lost is the heat the node gained, and the
//! reactor channel 'wall heat flow' (heat into the gas) is about h·A·(T_w − T_g) at the start. The mass fractions of
//! the reactor (Y_<species>) are recorded next to the mole fractions and agree with them: Y_O2 = 32 / (32 + 3.76 · 28.014).
//! Skipped without Cantera.

mod common;
use common::*;

#[test]
fn reactor_wall_heat_reaches_the_thermal_node() {
    if !omp::gas::cantera::available() {
        eprintln!("skipped: Cantera is not linked");
        return;
    }
    let (vol, p0, tg0, tw0, c, ha) = (1e-3, 5.0e5, 800.0, 300.0, 2.0, 5.0);
    let mut b = B::new("reactor heat interface", "");
    let r = b.add(
        "chem_reactor",
        "Reactor",
        0.0,
        0.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("comp", ch("Air (oxidizer)")),
            ("T0", n(tg0)),
            ("p0", n(p0)),
            ("reactor", ch("Constant volume (adiabatic)")),
            ("species", Value::Text("O2, N2".into())),
            ("v", n(vol)),
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(ha / 0.05)),
            ("a_wall", n(0.05)),
        ],
    );
    let shell = b.add("th_mass", "Shell", 200.0, 0.0, &[("c", n(c)), ("T0", n(tw0))]);
    b.con(r, "heat", shell, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    // time constant 1 / (h·A (1/C_gas + 1/C)) ≈ 0.18 s
    s.t_end = 1.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    let res = run(&b.p, 0);
    let mech = omp::gas::thermo::load("h2o2.yaml", "").unwrap();
    let y = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let mix = mech.mix(&y);
    let m = channel(&res, "Reactor", "rho")[0] * vol;
    let (tg, tw) = (channel(&res, "Reactor", "T"), channel(&res, "Shell", "temperature"));
    let q_wall = channel(&res, "Reactor", "wall heat flow");
    // the gas starts at the requested state
    assert!(rel(tg[0], tg0) < 1e-9 && rel(m, p0 * vol / (mix.r * tg0)) < 1e-6, "T = {} K, mass {m} kg", tg[0]);
    // the gas is hotter than the shell: heat flows out of the gas, about h·A·(T_w − T_g) over the first step
    assert!(q_wall[1] < 0.0 && rel(q_wall[1], ha * (tw0 - tg0)) < 0.1, "wall heat flow {} W", q_wall[1]);
    // energy bookkeeping at every output: heat lost by the gas = heat gained by the node (constant volume: internal energy)
    let q_total = m * (mix.e(tg0) - mix.e(*tg.last().unwrap()));
    for k in 1..res.time.len() {
        let q_gas = m * (mix.e(tg0) - mix.e(tg[k]));
        let q_node = c * (tw[k] - tw0);
        assert!((q_gas - q_node).abs() < 2e-3 * q_total.abs(), "t = {}: gas lost {q_gas} J, node gained {q_node} J", res.time[k]);
    }
    // common final temperature from the energy balance
    let total = m * mix.e(tg0) + c * tw0;
    let (mut lo, mut hi) = (tw0, tg0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if m * mix.e(mid) + c * mid > total { hi = mid } else { lo = mid }
    }
    let tf = 0.5 * (lo + hi);
    let (tgf, twf) = (*tg.last().unwrap(), *tw.last().unwrap());
    assert!(rel(tgf, tf) < 0.01 && rel(twf, tf) < 0.01, "final T gas {tgf} K, node {twf} K vs energy balance {tf} K");
    assert!((tgf - twf).abs() < 0.5, "not settled: {tgf} / {twf} K");
    // mass and mole fractions of the recorded species agree
    let (yo2, xo2) = (channel(&res, "Reactor", "Y_O2"), channel(&res, "Reactor", "X_O2"));
    let want = 32.0 / (32.0 + 3.76 * 28.014);
    assert!(rel(*yo2.last().unwrap(), want) < 2e-3, "Y_O2 = {} vs {want}", yo2.last().unwrap());
    assert!(rel(*xo2.last().unwrap(), 1.0 / 4.76) < 1e-3, "X_O2 = {}", xo2.last().unwrap());
}
