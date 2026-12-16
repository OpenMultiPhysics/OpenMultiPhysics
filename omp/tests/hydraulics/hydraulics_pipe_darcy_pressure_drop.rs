//! Pressure drop of a water pipe against Darcy-Weisbach with the Colebrook friction factor, plus the static head.
//!
//! 60 L/min of water at 20 C (rho = 998.2 kg/m3, mu = 1.002 mPa s) through 50 m of 25 mm pipe, roughness 15 um,
//! rise 2 m, sum of loss coefficients 1.5:
//!   v = Q/A, Re = rho v D/mu, f from Colebrook-White,
//!   dp = (f L/D + K) rho v^2/2 + rho g dz.
//! Tolerance 1.5 %: the liquid properties of the model (Kell density, Vogel viscosity) differ from the table values
//! by about 0.2 %, and the friction factor is sensitive to the Reynolds number through the exponent -0.2.

use crate::common::*;

fn colebrook(re: f64, rr: f64) -> f64 {
    let mut inv = 7.0;
    for _ in 0..200 {
        inv = -2.0 * (rr / 3.7 + 2.51 * inv / re).log10();
    }
    1.0 / (inv * inv)
}

#[test]
fn pipe_darcy_pressure_drop() {
    let mut b = B::new("pipe", "Darcy-Weisbach check");
    let src = b.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: 60.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let pipe = b.add(
        "hyd_pipe",
        "Pipe",
        200.0,
        0.0,
        &[("len", n(50.0)), ("d", n(25.0)), ("rough", n(15.0)), ("k_minor", n(1.5)), ("dz", n(2.0))],
    );
    let tank = b.add("hyd_tank", "Tank", 400.0, 0.0, &[("T0", n(293.15))]);
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", tank, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let (rho, mu, d, len) = (998.2, 1.002e-3, 0.025, 50.0);
    let q = 60.0 / 60000.0;
    let v = q / (std::f64::consts::PI / 4.0 * d * d);
    let re = rho * v * d / mu;
    let fr = colebrook(re, 15e-6 / d);
    let expected = (fr * len / d + 1.5) * rho * v * v / 2.0 + rho * 9.80665 * 2.0;
    let got = last(&r, "Pipe", "pressure drop");
    assert!(rel(got, expected) < 0.015, "dp {got} Pa vs {expected} Pa (Re {re:.0}, f {fr:.5})");
    let re_model = last(&r, "Pipe", "Reynolds number");
    assert!(rel(re_model, re) < 0.01, "Re {re_model} vs {re}");
    // the flow channel is the volume flow at the density of the pipe (its mean pressure); the source imposes it at the
    // density of the inlet node, and the Tait compressibility of water gives rho(p) a slope of 1/B = 4.5e-10 1/Pa: the
    // pipe mean pressure is about 0.85 bar below the inlet node, so the two volume flows differ by about 4e-5 (the mass
    // flows agree to the solver residual)
    assert!(rel(last(&r, "Pipe", "flow"), 60.0) < 1e-4, "flow {}", last(&r, "Pipe", "flow"));
}
