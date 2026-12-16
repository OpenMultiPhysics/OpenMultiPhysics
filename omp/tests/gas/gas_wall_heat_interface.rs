//! Gas ↔ thermal network coupling through the heat interface of a gas volume: a closed, otherwise adiabatic vessel of
//! hot air (20 bar, 600 K, 10 L) exchanges heat h·A·(T_w − T) with a Thermal Mass C at 300 K. The isolated pair
//! conserves energy, m·e(T_g0) + C·T_w0 = m·e(T_f) + C·T_f, so both settle at the common T_f; at every instant the
//! heat the gas lost is the heat the node gained.

use crate::common::*;

#[test]
fn gas_wall_heat_reaches_the_thermal_node() {
    let (v, p0, tg0, tw0, c, ha) = (0.01, 2.0e6, 600.0, 300.0, 100.0, 2.5);
    let mut b = B::new("wall heat interface", "");
    let vol = b.add(
        "gas_volume",
        "Vessel",
        0.0,
        0.0,
        &[
            ("v", n(v)),
            ("p0", n(p0)),
            ("T0", n(tg0)),
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(ha / 0.05)),
            ("a_wall", n(0.05)),
            ("T_wall", n(999.0)),
        ],
    );
    let wall = b.add("th_mass", "Wall", 200.0, 0.0, &[("c", n(c)), ("T0", n(tw0))]);
    b.con(vol, "heat", wall, "node");
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 200.0;
    s.dt = 0.02;
    s.out_dt = 1.0;
    let r = run(&b.p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let m = p0 * v / (mix.r * tg0);
    let (tg, tw) = (channel(&r, "Vessel", "temperature"), channel(&r, "Wall", "temperature"));
    assert!(rel(channel(&r, "Vessel", "mass")[0], m) < 1e-9);
    // energy bookkeeping at every output: heat lost by the gas = heat gained by the node
    for k in 1..r.time.len() {
        let q_gas = m * (mix.e(tg0) - mix.e(tg[k]));
        let q_node = c * (tw[k] - tw0);
        assert!(
            (q_gas - q_node).abs() < 1e-3 * q_gas.abs().max(c),
            "t = {}: gas lost {q_gas} J, node gained {q_node} J",
            r.time[k]
        );
    }
    // common final temperature from the energy balance (time constant ≈ 19 s, 200 s run)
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
}
