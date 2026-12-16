//! Heat interfaces wired directly to painted faces of a multiphysics thermal FE bar (L = 0.2 m, 0.02 × 0.02 m,
//! k = 50 W/(m·K), ρ = 1000 kg/m³, c_p = 100 J/(kg·K), other faces insulated, Hexa 8, A = 4e-4 m², C = ρ·c_p·A·L = 8 J/K):
//! a Fixed Temperature fixes the surface nodes, a Heat Flow Source becomes the uniform flux P/A.
//! * Steady 1D slab: T(x = 0) = 300 K fixed, P = 4 W into x = L: T(L) = 300 + P·L/(k·A) = 340 K, the profile is linear, so the
//!   part minimum / maximum are the two face temperatures and the flux through the part k·A·(T_max − T_min)/L equals P
//!   (the heat the lumped source hands to the FE surface is carried to the fixed face). Linear elements are exact for a
//!   linear profile; transient run to steady state (slowest time constant 4L²ρc/(π²k) = 32 s, 600 s = 18 of them),
//!   implicit Euler at dt = 5 s. Tolerance 0.02 K (the remaining transient is below 1e-6 K) and 0.5 % on the flux.
//! * Pulse with time function, insulated bar: P = 4 W from 0.5 s to 100.5 s (100 steps of 1 s: 400 J; the source is
//!   evaluated at the end of each step) heats the bar; the implicit Euler step conserves the heat content exactly, so
//!   once the temperature has equalized (slowest time constant L²ρc/(π²k) = 8.1 s, run to 400 s) the whole bar is at
//!   T0 + 400 J / 8 J/K = 350 K (1e-2 K; the node mean, minimum and maximum agree).

use crate::common::*;

fn bar(b: &mut B) -> u32 {
    let (l, side) = (0.2f64, 0.02f64);
    let bar = b.add(
        "fe_solid",
        "Bar",
        300.0,
        0.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.01)),
            ("min_size", n(0.01)),
            ("rho", n(1000.0)),
            ("k", n(50.0)),
            ("cp", n(100.0)),
            ("T0", n(300.0)),
        ],
    );
    b.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l, side, side],
            vec![plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    bar
}

fn transient(p: &mut Project, t_end: f64, dt: f64) {
    let s = &mut p.study;
    s.kind = StudyKind::Transient;
    s.t_end = t_end;
    s.dt = dt;
    s.out_dt = dt * 10.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
}

#[test]
fn fe_direct_fixed_temperature_and_heat_source_slab() {
    let (l, a, k, pw) = (0.2f64, 4e-4f64, 50.0f64, 4.0f64);
    let mut b = B::new("slab", "");
    let bar = bar(&mut b);
    let fix = b.add("th_temperature", "Fixed", 100.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let src = b.add("th_heat_source", "Heater", 500.0, 0.0, &[("P", f(FnSpec::Const { v: pw }))]);
    b.con(fix, "node", bar, "x0");
    b.con(src, "node", bar, "x1");
    let mut p = b.p;
    transient(&mut p, 600.0, 5.0);
    let r = run(&p, 0);
    let t_exact = 300.0 + pw * l / (k * a);
    let (t0, t1) = (last(&r, "Bar", "x0 temperature mean"), last(&r, "Bar", "x1 temperature mean"));
    assert!((t0 - 300.0).abs() < 1e-6, "fixed face {t0} K");
    assert!((t1 - t_exact).abs() < 0.02, "heated face {t1} K vs {t_exact} K");
    let (tmin, tmax) = (last(&r, "Bar", "part temperature min"), last(&r, "Bar", "part temperature max"));
    assert!((tmin - 300.0).abs() < 0.02 && (tmax - t_exact).abs() < 0.02, "profile extremes {tmin} K, {tmax} K");
    let q_fe = k * a * (tmax - tmin) / l;
    assert!(rel(q_fe, pw) < 5e-3, "flux through the part {q_fe} W vs source {pw} W");
    // Fixed Temperature wired directly to the FE surface must report the heat it absorbs (heat flow out = +P, heat flow in = -P)
    let q_out = last(&r, "Fixed", "heat flow out");
    let q_in = last(&r, "Fixed", "heat flow in");
    assert!(rel(q_out, pw) < 5e-3, "Fixed on FE surface reports heat flow out {q_out} W vs source {pw} W");
    assert!((q_out + q_in).abs() < 1e-9 * pw.abs(), "Fixed heat flow out {q_out} W + heat flow in {q_in} W != 0");
}

#[test]
fn fe_direct_heat_source_pulse_conserves_energy() {
    let mut b = B::new("pulse", "");
    let bar = bar(&mut b);
    let src = b.add(
        "th_heat_source",
        "Heater",
        500.0,
        0.0,
        &[("P", f(FnSpec::Pulse { t_on: 0.5, t_off: 100.5, value: 4.0 }))],
    );
    b.con(src, "node", bar, "x1");
    let mut p = b.p;
    transient(&mut p, 400.0, 1.0);
    let r = run(&p, 0);
    let exact = 300.0 + 4.0 * 100.0 / (1000.0 * 100.0 * 0.2 * 4e-4);
    for c in ["part temperature min", "part temperature max", "part temperature mean"] {
        let t = last(&r, "Bar", c);
        assert!((t - exact).abs() < 1e-2, "{c}: {t} K vs {exact} K (400 J into 8 J/K)");
    }
}
