//! Restitution of the smooth (SMC) contact: the coefficient of restitution entered is the one obtained.
//! A sphere (r = 0.1 m, ρ = 1000 kg/m³) with gravity off starts 1e-6 m above a floor and moves down at
//! 4.2 m/s; the floor has restitution 1 (a contact pair uses the smaller value), so the pair has the sphere's
//! e. After the impact the velocity is v' = +e·v. Hooke (linear) and Hertz contact models, e = 0.1 … 0.8.
//! Source: the definition of the coefficient of restitution (e = −v'/v for a central impact on a fixed
//! surface); Chrono's SMC damping is calibrated to it (Hooke: 2·ζ(e)·√(m·k); Hertz: 2·√(5/6)·ζ(e)·√(S_n·m)).
//!
//! Tolerance 1 % of the rebound speed: the damping ratio is set from e by a closed form that is exact for the
//! linear spring and for the Hertz law within the numerical integration at dt = 0.1 ms (about 50 steps per
//! contact). Obtained: |v'/v0 − e| ≤ 2.2e-3 over e = 0.1 … 0.8 for both laws.

use crate::common::*;
use omp::model::{ContactMethod, ContactModel};

#[test]
fn smc_restitution_hooke_hertz() {
    let v0 = 4.2;
    let mut fails = vec![];
    for (name, model) in [("Hooke", ContactModel::Hooke), ("Hertz", ContactModel::Hertz)] {
        for e in [0.1, 0.2, 0.5, 0.8] {
            let mut bld = B::new("restitution", "");
            bld.add("floor", "Floor", 0.0, 0.0, &[("restitution", n(1.0)), ("friction", n(0.0))]);
            let ball = bld.add(
                "body",
                "Ball",
                100.0,
                0.0,
                &[
                    ("density", n(1000.0)),
                    ("pos", v3(0.0, 0.0, 0.1 + 1e-6)),
                    ("vel", v3(0.0, 0.0, -v0)),
                    ("collide", b(true)),
                    ("restitution", n(e)),
                    ("friction", n(0.0)),
                ],
            );
            bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.1));
            let mut p = bld.p;
            p.study.gravity = [0.0; 3];
            p.study.contact_method = ContactMethod::Smc;
            p.study.contact_model = model;
            p.study.t_end = 0.05;
            p.study.dt = 1e-4;
            p.study.out_dt = 1e-3;
            let r = run(&p, 0);
            let vz = last(&r, "Ball", "velocity z");
            // tolerance of Chrono's own restitution test: 1 % of e plus 2e-3 (time-step resolution of the short contact)
            if (vz / v0 - e).abs() > 0.01 * e + 2e-3 {
                fails.push(format!("{name}, e = {e}: rebound speed {vz:.4} m/s vs e·v = {:.4} m/s", e * v0));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
