//! Gear (ChLinkLockGear) and belt pulley (ChLinkLockPulley) between bodies whose frames are rotated relative to each
//! other: "body B takes the same shaft direction in space". The shaft axis used to be taken in the frame of B
//! unchanged, so a rotated B had its shaft turned (or reversed), and the speed ratio came out wrong or with the wrong sign.
//!
//! Two spheres (isotropic inertia, so the body orientation does not matter for the dynamics) on revolute joints about
//! the global Z axis, pitch radii r_A = 0.1 m, r_B = 0.2 m, A spinning at 10 rad/s, B started at the consistent speed:
//! external gear ω_B = −(r_A/r_B)·ω_A = −5 rad/s, belt ω_B = +(r_A/r_B)·ω_A = +5 rad/s. The angular velocities are read
//! in the global frame. B is rotated by (0,0,0), a half turn about X (local z reversed), a quarter turn about Y and a
//! general rotation (30, 60, 20) degrees; the speeds must stay at their values over 1 s (tolerance 1e-3: the coupling is
//! kinematic) and the kinetic energy of the frictionless pair constant (1e-3).

use crate::common::*;

#[test]
fn gear_pulley_rotated_body_b() {
    let (ra, rb, wa) = (0.1, 0.2, 10.0);
    for (kind, wb) in [("gear_3d", -ra / rb * wa), ("pulley", ra / rb * wa)] {
        for rot in [[0.0, 0.0, 0.0], [180.0, 0.0, 0.0], [0.0, 90.0, 0.0], [30.0, 60.0, 20.0]] {
            let mut bld = B::new("rotated shaft", "");
            let gnd = bld.add("ground", "Truss", 0.0, 0.0, &[]);
            let sphere = |bld: &mut B, name: &str, x: f64, w: f64, rot: [f64; 3]| {
                let id = bld.add(
                    "body",
                    name,
                    0.0,
                    0.0,
                    &[
                        ("density", n(1000.0)),
                        ("pos", v3(x, 0.0, 0.0)),
                        ("rot", v3(rot[0], rot[1], rot[2])),
                        ("angvel", v3(0.0, 0.0, w)),
                    ],
                );
                bld.set_geom(id, sphere_asset(name, [0.0; 3], 0.05));
                id
            };
            let a = sphere(&mut bld, "GearA", 0.0, wa, [0.0; 3]);
            let bb = sphere(&mut bld, "GearB", ra + rb, wb, rot);
            for (name, body, x) in [("ShaftA", a, 0.0), ("ShaftB", bb, ra + rb)] {
                let j = bld.add("revolute", name, 0.0, 0.0, &[("pos", v3(x, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
                bld.con(j, "A", body, "frame");
                bld.con(j, "B", gnd, "frame");
            }
            let pair = bld.add(kind, "Pair", 0.0, 0.0, &[("ra", n(ra)), ("rb", n(rb))]);
            bld.con(pair, "A", a, "frame");
            bld.con(pair, "B", bb, "frame");
            bld.add("energy_probe", "Energy", 0.0, 0.0, &[]);
            let mut p = bld.p;
            p.study.gravity = [0.0; 3];
            p.study.t_end = 1.0;
            p.study.dt = 1e-3;
            p.study.out_dt = 0.01;
            let r = run(&p, 0);
            for (name, w) in [("GearA", wa), ("GearB", wb)] {
                let x = last(&r, name, "angular velocity z");
                assert!(rel(x, w) < 1e-3, "{kind}, B rotated by {rot:?}: {name} ω = {x} vs {w}");
            }
            let ke = channel(&r, "Energy", "kinetic energy (bodies)");
            let drift = ke.iter().fold(0.0f64, |m, e| m.max((e - ke[0]).abs()));
            assert!(
                drift < 1e-3 * ke[0],
                "{kind}, B rotated by {rot:?}: kinetic energy drifts by {drift} of {}",
                ke[0]
            );
        }
    }
}
