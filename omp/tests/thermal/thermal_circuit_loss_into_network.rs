//! Circuit losses on a heat interface flow into a lumped heat network: 10 V on a 10 Ω resistor dissipates 10 W, which
//! flows through a 1 K/W conduction to a fixed 300 K, so the thermal mass (20 J/K) at the resistor settles at
//! 300 K + 10 W·1 K/W = 310 K (the resistor's own temperature channel in °C: 310 − 273.15 = 36.85). Run for 400 s
//! (20 τ, τ = R·C = 20 s) at dt = 0.1 s. Tolerances: 0.05 K on both temperatures, 0.2 % on the heat flow.

use crate::common::*;

#[test]
fn thermal_circuit_loss_into_network() {
    // 10 V on 10 Ω: 10 W through 1 K/W to 300 K → 310 K at the resistor
    let mut b = B::new("rnet", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(10.0))]);
    // α = 0: a heat-wired resistor follows the node temperature through α (default 0.0039/K); this test checks the heat path at the nominal power
    let r = b.add("el_resistor", "R1", 150.0, 0.0, &[("r", n(10.0)), ("alpha_r", n(0.0))]);
    let g = b.add("el_ground", "GND", 75.0, 100.0, &[]);
    let m = b.add("th_mass", "Case", 150.0, 200.0, &[("c", n(20.0)), ("T0", n(300.0))]);
    let k = b.add("th_conduction", "Rth", 300.0, 200.0, &[("r", n(1.0))]);
    let a = b.add("th_temperature", "Amb", 450.0, 200.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(v, "p", r, "p");
    b.con(r, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(r, "heat", m, "node");
    b.con(k, "a", m, "node");
    b.con(k, "b", a, "node");
    let mut p = b.p;
    p.study.t_end = 400.0;
    p.study.dt = 0.1;
    p.study.out_dt = 1.0;
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let res = run(&p, 0);
    assert_abs_below(last(&res, "Case", "temperature"), 310.0, 0.05, "Case temperature");
    assert_abs_below(last(&res, "R1", "temperature"), 310.0 - 273.15, 0.05, "R1 temperature vs 310.0 - 273.15");
    assert_rel_below(last(&res, "Rth", "heat flow"), 10.0, 2e-3, "heat flow through Rth");
}
