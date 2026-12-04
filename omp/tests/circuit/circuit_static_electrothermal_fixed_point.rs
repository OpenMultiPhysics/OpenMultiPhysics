//! Static study of a self-heating resistor: the DC operating point and the steady heat network are iterated until they
//! agree. 24 V on R(T) = R0·(1 + α·(T − T_ref)), R0 = 4.8 Ω, α = 0.004 /K, T_ref = 25 °C, wired to a thermal node that
//! leaks through R_th = 0.6 K/W to a fixed 298.15 K (= T_ref). With ΔT = T − T_ref: ΔT = R_th·V²/R(ΔT), i.e.
//! ΔT·(1 + α·ΔT) = k with k = V²·R_th/R0 = 72 K, ΔT = (−1 + sqrt(1 + 4·α·k))/(2·α) = 58.37 K, R = R0·(1 + α·ΔT) = 5.921 Ω,
//! P = V²/R = 97.29 W. (Old code solved the network before the circuit, with zero Joule heat: ΔT = 0.)
//! Tolerances: 0.01 K on the node (the iteration stops below 1e-6 K), 1e-4 relative on R and P.

use crate::common::*;

#[test]
fn static_circuit_and_heat_network_reach_the_self_heating_fixed_point() {
    let (v, r0, alpha, rth, ta) = (24.0, 4.8, 0.004, 0.6, 298.15);
    let mut m = B::new("static self-heating", "");
    let src = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(v))]);
    let h = m.add("el_resistor", "H1", 150.0, 0.0, &[("r", n(r0)), ("alpha_r", n(alpha)), ("T_ref", n(25.0))]);
    let g = m.add("el_ground", "GND", 75.0, 100.0, &[]);
    let node = m.add("th_mass", "Plate", 150.0, 200.0, &[("c", n(60.0)), ("T0", n(ta))]);
    let k = m.add("th_conduction", "Rth", 300.0, 200.0, &[("r", n(rth))]);
    let amb = m.add("th_temperature", "Amb", 450.0, 200.0, &[("T", f(FnSpec::Const { v: ta }))]);
    m.con(src, "p", h, "p");
    m.con(h, "n", g, "p");
    m.con(src, "n", g, "p");
    m.con(h, "heat", node, "node");
    m.con(k, "a", node, "node");
    m.con(k, "b", amb, "node");
    let mut p = m.p;
    p.study.kind = StudyKind::Static;
    let r = run(&p, 0);
    let kk = v * v * rth / r0;
    let dt = (-1.0 + (1.0 + 4.0 * alpha * kk).sqrt()) / (2.0 * alpha);
    let r_x = r0 * (1.0 + alpha * dt);
    let tp = last(&r, "Plate", "temperature");
    assert!((tp - (ta + dt)).abs() < 0.01, "plate {tp} K vs {} K", ta + dt);
    assert!(rel(last(&r, "H1", "resistance"), r_x) < 1e-4, "resistance {} vs {r_x}", last(&r, "H1", "resistance"));
    assert!(rel(last(&r, "H1", "power"), v * v / r_x) < 1e-4, "power {} vs {}", last(&r, "H1", "power"), v * v / r_x);
}
