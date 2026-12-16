//! Consistent start of an electrode wired to a circuit: a parallel-plate part (ε_r = 1000, A = 20 × 20 mm,
//! d = 1 mm, insulating side faces, so C = ε A / d = 3.54 nF exactly for linear tetrahedra) whose bottom electrode is
//! held at V0 = 100 V (not wired) and whose top electrode is wired through R = 10 kΩ to circuit ground. The
//! capacitor starts uncharged (circuit initial conditions, no DC operating point), so at t = 0 the top plate is at
//! V0 with no charge, and it then discharges through R: V_top(t) = V0 e^(−t/RC), Q_top = C (V_top − V0), and the
//! electrode current has the magnitude (V0/R) e^(−t/RC) from the first step on (RC = 35.4 µs).
//!
//! A start with the wired electrode at 0 V while the circuit is at V0 shows up as Q_top(0) = −C V0 and a current of
//! about C V0 / Δt = 100 V0/R in the first step.

use crate::common::*;

#[test]
fn electrostatics_floating_start() {
    let e0 = 8.8541878128e-12;
    let (d, w, eps_r, r_ohm, v0) = (1e-3f64, 0.02f64, 1000.0f64, 1e4f64, 100.0f64);
    let c = eps_r * e0 * w * w / d;
    let tau = r_ohm * c;
    let mut bld = B::new("Floating plate discharging through a resistor", "");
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
            vec![plane_area("top", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("bottom", [d, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    let top = bld.add("voltage_bc", "Top plate", 250.0, 200.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(top, "surface", bl, "top");
    let bot = bld.add("voltage_bc", "Bottom plate", 550.0, 200.0, &[("V", f(FnSpec::Const { v: v0 }))]);
    bld.con(bot, "surface", bl, "bottom");
    let res = bld.add("el_resistor", "R", 120.0, 100.0, &[("r", n(r_ohm))]);
    let gnd = bld.add("el_ground", "GND", 0.0, 300.0, &[]);
    bld.con(res, "p", top, "pin");
    bld.con(res, "n", gnd, "p");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    // start from the initial conditions (capacitor uncharged), not from the DC operating point
    p.study.circuit.dc_init = false;
    p.study.t_end = 3.0 * tau;
    p.study.dt = tau / 100.0;
    p.study.out_dt = tau / 100.0;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let v = channel(&r, "Top plate", "surface potential (mean)");
    let q = channel(&r, "Top plate", "charge Q");
    let i = channel(&r, "Top plate", "current I (into part)");
    // t = 0: the uncharged capacitor carries the top plate to V0 (the circuit's initial state; its probe step of
    // 1 ns leaves V0 (1 − 1 ns / RC) = V0 (1 − 3e-5))
    assert!(r.time[0].abs() < 1e-15, "first frame at t = {} s", r.time[0]);
    assert!((v[0] - v0).abs() < 1e-4 * v0, "t = 0: V_top = {} V, expected V0 = {v0} V (uncharged capacitor)", v[0]);
    assert!(q[0].abs() < 1e-4 * c * v0, "t = 0: Q_top = {} C, expected 0 (C V0 = {} C)", q[0], c * v0);
    // first step: the discharge current flows out of the top plate (I_into_part < 0), no charge step
    let i_exact_1 = v0 / r_ohm * (-r.time[1] / tau).exp();
    assert!(i[1] < 0.0, "first step: discharge current into part must be negative, got {} A", i[1]);
    assert!(rel(-i[1], i_exact_1) < 0.015, "first step: -I = {} A, expected (V0/R) e^(−t/RC) = {i_exact_1} A", -i[1]);
    for frac in [1.0, 2.0] {
        let k = index_at_time(&r.time, frac * tau);
        let t = r.time[k];
        let exact = v0 * (-t / tau).exp();
        assert!((v[k] - exact).abs() < 2e-3 * v0, "t = {t} s: V_top = {} V, expected V0 e^(−t/RC) = {exact} V", v[k]);
        assert!(
            rel(q[k], c * (v[k] - v0)) < 1e-6,
            "t = {t} s: Q_top = {} C, C (V_top − V0) = {} C",
            q[k],
            c * (v[k] - v0)
        );
        let i_exact = (v0 / r_ohm) * (-t / tau).exp();
        assert!(i[k] < 0.0, "t = {t} s: discharge current into part must be negative, got {} A", i[k]);
        assert!(rel(-i[k], i_exact) < 0.015, "t = {t} s: -I = {} A, expected (V0/R) e^(−t/RC) = {i_exact} A", -i[k]);
    }
}
