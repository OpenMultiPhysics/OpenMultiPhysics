//! Straight pin fin with an adiabatic tip as a lumped chain (Static study): 40 conduction segments k·A/Δx
//! and a convection h·P·Δx at every node (half at the tip) to 300 K air, base held at 350 K. The heat leaving
//! the base is q = √(h·P·k·A)·θ_b·tanh(m·L), m = √(h·P/(k·A)) (aluminium rod, d = 10 mm, L = 0.1 m, h = 25).

use crate::common::*;

#[test]
fn pin_fin_heat_flow_matches_tanh() {
    let (k, d, l, h, nseg) = (200.0f64, 0.01f64, 0.1f64, 25.0f64, 40usize);
    let (area, per) = (std::f64::consts::PI * d * d / 4.0, std::f64::consts::PI * d);
    let dx = l / nseg as f64;
    let mut b = B::new("fin", "");
    let base = b.add("th_temperature", "Base", 0.0, 0.0, &[("T", f(FnSpec::Const { v: 350.0 }))]);
    let mut prev = (base, "node");
    for s in 0..nseg {
        let c = b.add(
            "th_conduction",
            &format!("K{s}"),
            0.0,
            0.0,
            &[("mode", ch("Thermal conductance")), ("g", n(k * area / dx))],
        );
        b.con(prev.0, prev.1, c, "a");
        let frac = if s == nseg - 1 { 0.5 } else { 1.0 };
        let cv = b.add(
            "th_convection",
            &format!("H{s}"),
            0.0,
            0.0,
            &[("h", n(h)), ("area", n(frac * per * dx)), ("Tf", f(FnSpec::Const { v: 300.0 }))],
        );
        b.con(c, "b", cv, "surface");
        prev = (c, "b");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    // the half cell at the base node convects h·P·Δx/2·θ_b outside the first conduction
    let q = last(&r, "K0", "heat flow") + h * per * 0.5 * dx * 50.0;
    let m = (h * per / (k * area)).sqrt();
    let exact = (h * per * k * area).sqrt() * 50.0 * (m * l).tanh();
    println!("base heat flow {q} W vs {exact} W (mL = {})", m * l);
    assert_rel_below(q, exact, 2e-3, "fin base heat flow vs closed form");
}
