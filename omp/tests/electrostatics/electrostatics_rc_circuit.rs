//! FE capacitor in an RC circuit (circuit coupling of an electrode pin): a parallel-plate part (ε_r = 1000,
//! A = 20 × 20 mm, d = 1 mm, insulating side faces, so C = ε A / d = 3.54 nF exactly for linear tetrahedra) whose
//! plus electrode is wired through R = 10 kΩ to a 10 V DC source; the other electrode is grounded (0 V, not wired:
//! the potential reference of the part is circuit ground). The capacitor voltage follows
//! V(t) = V0 (1 − e^(−t/RC)) (RC = 35.4 µs). The FE field follows the circuit node every step, so the electrode
//! charge is Q = C V (residual charge, solver precision) and the electrode current is the circuit current.

use crate::common::*;

#[test]
fn electrostatics_rc_circuit() {
    let e0 = 8.8541878128e-12;
    let (d, w, eps_r, r_ohm, v0) = (1e-3f64, 0.02f64, 1000.0f64, 1e4f64, 10.0f64);
    let c = eps_r * e0 * w * w / d;
    let tau = r_ohm * c;
    let mut bld = B::new("FE capacitor in an RC circuit", "");
    let bl = bld.add(
        "fe_solid",
        "Capacitor",
        400.0,
        200.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(1e-3)),
            ("min_size", n(1e-3)),
            ("eps", n(eps_r * e0)),
        ],
    );
    bld.set_fe(
        bl,
        solid_box(
            [0.0; 3],
            [d, w, w],
            vec![plane_area("plus", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("zero", [d, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    let top = bld.add("voltage_bc", "Top plate", 250.0, 200.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(top, "surface", bl, "plus");
    let bot = bld.add("voltage_bc", "Bottom plate", 550.0, 200.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(bot, "surface", bl, "zero");
    let src = bld.add("el_vsource", "Source", 0.0, 100.0, &[("dc", n(v0))]);
    let res = bld.add("el_resistor", "R", 120.0, 100.0, &[("r", n(r_ohm))]);
    let gnd = bld.add("el_ground", "GND", 0.0, 300.0, &[]);
    bld.con(src, "p", res, "p");
    bld.con(res, "n", top, "pin");
    bld.con(src, "n", gnd, "p");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    // start from the initial conditions (capacitor uncharged), not from the DC operating point
    p.study.circuit.dc_init = false;
    p.study.t_end = 5.0 * tau;
    p.study.dt = tau / 100.0;
    p.study.out_dt = tau / 100.0;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let cap = last(&r, "Capacitor", "capacitance C");
    assert!(rel(cap, c) < 1e-6, "C = {cap} F, expected ε A/d = {c} F");
    let v = channel(&r, "Top plate", "surface potential (mean)");
    let q = channel(&r, "Top plate", "charge Q");
    for frac in [1.0, 2.0, 4.0] {
        let k = index_at_time(&r.time, frac * tau);
        let t = r.time[k];
        let exact = v0 * (1.0 - (-t / tau).exp());
        assert!((v[k] - exact).abs() < 2e-3 * v0, "t = {t} s: V = {} V, expected V0 (1 − e^(−t/RC)) = {exact} V", v[k]);
        assert!(rel(q[k], c * v[k]) < 1e-6, "t = {t} s: Q = {} C, C V = {} C", q[k], c * v[k]);
    }
}
