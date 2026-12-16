//! A sphere rolling without slip on a floor (SMC contact) under the HHT and Newmark integrators keeps its speed and its
//! kinetic energy and stays on the floor. A material-fixed contact point on a rolling curved body lifts off the
//! surface by about R·(ω·h)²/2 within a step (chordal lift-off), and the contact force vanished while the frozen
//! Jacobian kept the contact stiffness, which destabilized these integrators; the contact point was also moved with a wrong
//! lever arm.
//!
//! Sphere R = 0.1 m, ρ = 1000 kg/m³ (m = 4.189 kg) rolling at v = 1 m/s (ω = v/R = 10 rad/s) with no rolling resistance,
//! gravity 9.81 m/s², contact stiffness E = 1e8 Pa, friction 0.5. Without losses
//! * the speed stays 1 m/s and the angular velocity 10 rad/s;
//! * the kinetic energy of the rolling sphere is (1/2)·m·v² + (1/2)·(2/5)·m·R²·ω² = (7/10)·m·v² = 2.932 J;
//! * the sphere stays in contact: its height stays between R − 0.5 mm and R (static penetration about 0.15 mm).
//! Cases: HHT at h = 1 and 3 ms, Newmark at 2 ms (ω·h up to 0.03: chordal lift 0.5·R·(ω·h)² = 45 µm, below the static
//! penetration). Tolerances: speed and energy 0.5 % (the runs gave constant speed and an energy within 0.1 %).

use crate::common::*;
use omp::model::ContactMethod;

#[test]
fn smc_rolling_sphere_implicit_energy() {
    let (r, rho, v0) = (0.1f64, 1000.0f64, 1.0f64);
    let m = 4.0 / 3.0 * std::f64::consts::PI * r.powi(3) * rho;
    let ke0 = 0.7 * m * v0 * v0;
    for (integrator, h) in [(Integrator::Hht, 1e-3), (Integrator::Hht, 3e-3), (Integrator::Newmark, 2e-3)] {
        let mut bld = B::new("rolling sphere", "");
        let fl = bld.add(
            "floor",
            "Floor",
            0.0,
            0.0,
            &[("friction", n(0.5)), ("restitution", n(0.0)), ("young", n(1e8)), ("rolling_friction", n(0.0))],
        );
        bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [40.0, 40.0, 0.2], [0.0; 3]));
        let ball = bld.add(
            "body",
            "Ball",
            200.0,
            0.0,
            &[
                ("density", n(rho)),
                ("pos", v3(0.0, 0.0, r)),
                ("vel", v3(v0, 0.0, 0.0)),
                ("angvel", v3(0.0, v0 / r, 0.0)),
                ("collide", b(true)),
                ("friction", n(0.5)),
                ("restitution", n(0.0)),
                ("young", n(1e8)),
                ("rolling_friction", n(0.0)),
            ],
        );
        bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], r));
        bld.add("energy_probe", "Energy", 0.0, 0.0, &[]);
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0, 0.0, -9.81];
        p.study.contact_method = ContactMethod::Smc;
        p.study.integrator = integrator;
        p.study.t_end = 2.0;
        p.study.dt = h;
        p.study.out_dt = 0.01;
        let res = run(&p, 0);
        let tag = format!("{integrator:?}, h = {h}");
        let vx = channel(&res, "Ball", "velocity x");
        let z = channel(&res, "Ball", "position z");
        let ke = channel(&res, "Energy", "kinetic energy (bodies)");
        let dv = vx.iter().fold(0.0f64, |a, v| a.max((v - v0).abs()));
        let dke = ke.iter().fold(0.0f64, |a, k| a.max((k - ke0).abs()));
        let (zmin, zmax) = (z.iter().cloned().fold(f64::MAX, f64::min), z.iter().cloned().fold(f64::MIN, f64::max));
        assert!(dv < 5e-3 * v0, "{tag}: speed deviates by {dv} m/s");
        assert!(dke < 5e-3 * ke0, "{tag}: kinetic energy deviates by {dke} J from {ke0}");
        assert!(zmin > r - 5e-4 && zmax < r + 1e-6, "{tag}: height between {zmin} and {zmax} m, radius {r}");
    }
}
