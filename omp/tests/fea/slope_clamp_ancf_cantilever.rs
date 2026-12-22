//! Slope Clamp (`slope_clamp`, ChLinkNodeSlopeFrame) on an ANCF cable: a pin (Fixed Support with the rotations released)
//! holds the position of the root node and the Slope Clamp holds its slope (the gradient direction xyzD); together they make
//! a clamped end. Source: Euler-Bernoulli beam theory and the geometry of the unstressed cable.
//!
//! Cable L = 1 m, d = 0.02 m, E = 2e11 Pa, EI = E·π·d⁴/64 = 1570.8 N·m², no gravity, element size 0.05 m, nonlinear statics.
//!   1. Slope held at its current (horizontal) value, tip load P = 3·EI·0.01 m / L³ = 47.12 N along -z: tip deflection
//!      P·L³/(3·EI) = 0.01 m (1 % of L, small enough for the linear formula) and a root force reaction Fz = P (equilibrium).
//!      Without the slope clamp the pinned cable would be a mechanism (it would rotate about the pin), so a finite
//!      cantilever deflection tests the constraint. Tolerance 1 % (ANCF cable element error; the run gave -0.018 % on the
//!      deflection and exactly P on the reaction).
//!   2. Slope held at a given absolute direction (cos θ, 0, sin θ), θ = 5°, no load: the only unstressed shape of the
//!      pinned cable that has this root slope is the straight cable rotated by θ about the pin, so the tip ends at
//!      (L·cos θ - L, 0, L·sin θ) displaced from its start = (-3.8053e-3, 0, 8.7156e-2) m. Tolerance 0.5 % on z and
//!      5e-5 m on x (the run gave 8.7156e-2 and -3.8053e-3).

use crate::common::*;

const L: f64 = 1.0;
const D: f64 = 0.02;
const E: f64 = 2e11;

/// ANCF cable cantilever (pin + slope clamp at end A) with the slope clamp attributes `clamp`, optionally with a tip force.
fn clamped_cable(kind: &str, clamp: &[(&str, Value)], tip_force: Option<f64>) -> CaseResult {
    let mut bld = B::new("ANCF clamp", "");
    let cb = bld.add(
        "fe_line",
        "Cable",
        300.0,
        100.0,
        &[
            ("element", ch("ANCF cable")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("d", n(D)),
            ("E", n(E)),
            ("rho", n(1000.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(cb, line(vec![[0.0; 3], [L, 0.0, 0.0]], vec![]));
    let pin = bld.add("fixed_support", "Pin", 100.0, 200.0, &[("crx", b(false)), ("cry", b(false)), ("crz", b(false))]);
    bld.con(pin, "to", cb, "end A");
    let sc = bld.add(kind, "Slope clamp", 100.0, 20.0, clamp);
    bld.con(sc, "to", cb, "end A");
    if let Some(p) = tip_force {
        let ld =
            bld.add("force", "Tip", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(ld, "to", cb, "end B");
    }
    let mut p = bld.p;
    static_study(&mut p);
    run(&p, 0)
}

#[test]
fn slope_clamp_holds_cable_slope_under_tip_load() {
    let ei = E * std::f64::consts::PI * D.powi(4) / 64.0;
    let delta = 0.01;
    let p = 3.0 * ei * delta / L.powi(3);
    let r = clamped_cable("slope_clamp", &[], Some(p));
    let z = last(&r, "Cable", "end B displacement z");
    assert!(rel(-z, delta) < 0.01, "tip deflection {} m vs P·L³/(3EI) = {delta} m", -z);
    let fz = last(&r, "Pin", "reaction Fz");
    assert!(rel(fz, p) < 0.01, "root reaction Fz = {fz} N vs the tip load {p} N");
}

#[test]
fn slope_clamp_absolute_direction_rotates_the_cable() {
    let theta = 5.0f64.to_radians();
    let (kind, key, option) = ("slope_clamp", "dir_mode", "Direction (absolute)");
    let r = clamped_cable(kind, &[(key, ch(option)), ("dir", v3(theta.cos(), 0.0, theta.sin()))], None);
    let (x, z) = (last(&r, "Cable", "end B displacement x"), last(&r, "Cable", "end B displacement z"));
    let (x_exact, z_exact) = (L * (theta.cos() - 1.0), L * theta.sin());
    measure("slope_clamp_absolute_tip_z", z, z_exact);
    measure("slope_clamp_absolute_tip_x", x, x_exact);
    assert!(rel(z, z_exact) < 0.005, "tip z displacement {z} m vs L·sin θ = {z_exact} m");
    assert!((x - x_exact).abs() < 5e-5, "tip x displacement {x} m vs L·(cos θ - 1) = {x_exact} m");
}
