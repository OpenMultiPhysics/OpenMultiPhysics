//! Hertz contact stiffness of the smooth (SMC) contact scales with the size of the bodies. A sphere of radius R
//! (ρ = 1000 kg/m³, E = 1 MPa, ν = 0.3 like the floor) rests on a floor under its weight F = m·g.
//!
//! Reference (Hertz): F = 4/3·E*·√R·δ^(3/2) with E* = 1/((1 − ν²)/E + (1 − ν²)/E) = E / (2·(1 − ν²)) and the
//! effective radius R of a sphere on a plane, so the indentation is δ = (9·F² / (16·E*²·R))^(1/3). For R = 0.03 m
//! δ = 0.42 mm, for R = 0.3 m (mass 1000× larger) δ = 19.7 mm (δ ∝ R^(5/3)). Source: Johnson, Contact Mechanics,
//! §4.2; Chrono ChContactSMC (Hertz model: kn = 2/3·Sn, Sn = 2·E_eff·√(R_eff·δ)).
//!
//! The ball starts touching the floor at rest and settles with the damping of a restitution-0 contact (clamped at
//! e = 0.01); δ is the mean over the last 10 % of the run. Tolerance 1 % (the Chrono contact distance of a sphere on
//! a box face is exact to 1e-6 m; δ is 4e-4 m for the small ball, so 1 % is 4e-6 m). Chrono computes the effective
//! radius of curvature from the shapes; obtained: 4.24420e-4 m and 1.96997e-2 m (Hertz 4.24420e-4 m, 1.96998e-2 m).

use crate::common::*;

#[test]
fn hertz_static_indentation() {
    let pi = std::f64::consts::PI;
    let (rho, young, nu, g) = (1000.0, 1e6, 0.3, 9.81);
    let e_star = young / (2.0 * (1.0 - nu * nu));
    let mut fails = vec![];
    for (radius, t_end) in [(0.03f64, 1.0f64), (0.3, 4.0)] {
        let force = rho * 4.0 / 3.0 * pi * radius.powi(3) * g;
        let delta = (9.0 * force * force / (16.0 * e_star * e_star * radius)).cbrt();
        let mut bld = B::new("hertz indentation", "");
        bld.add("floor", "Floor", 0.0, 0.0, &[("restitution", n(0.0)), ("friction", n(0.5)), ("young", n(young))]);
        let ball = bld.add(
            "body",
            "Ball",
            100.0,
            0.0,
            &[
                ("density", n(rho)),
                ("pos", v3(0.0, 0.0, radius)),
                ("collide", b(true)),
                ("restitution", n(0.0)),
                ("friction", n(0.5)),
                ("young", n(young)),
            ],
        );
        bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], radius));
        let mut p = bld.p;
        p.study.t_end = t_end;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-2;
        let r = run(&p, 0);
        let z = channel(&r, "Ball", "position z");
        let i0 = z.len() * 9 / 10;
        let z_rest = z[i0..].iter().sum::<f64>() / (z.len() - i0) as f64;
        let got = radius - z_rest;
        if rel(got, delta) > 0.01 {
            fails.push(format!("R = {radius} m: indentation {got:.4e} m vs Hertz {delta:.4e} m (F = {force:.3} N)"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
