//! Gear pair on hinged bodies (ChLinkLockGear), spinning freely: ω_B = −(r_A/r_B)·ω_A (external
//! mesh) and the kinetic energy of the frictionless pair is conserved.

use crate::common::*;

#[test]
fn gear_pair_kinematics() {
    let (ra, rb, wa) = (0.1, 0.2, 10.0);
    let wb = -ra / rb * wa;
    let mut bld = B::new("gear pair", "");
    let gnd = bld.add("ground", "Truss", 0.0, 0.0, &[]);
    let cyl = |bld: &mut B, name: &str, r: f64, x: f64, w: f64| {
        let id = bld.add(
            "body",
            name,
            0.0,
            0.0,
            &[("density", n(1000.0)), ("pos", v3(x, 0.0, 0.0)), ("angvel", v3(0.0, 0.0, w))],
        );
        bld.set_geom(id, cyl_asset(name, [0.0, 0.0, -0.025], [0.0, 0.0, 0.025], r));
        id
    };
    let ga = cyl(&mut bld, "GearA", ra, 0.0, wa);
    let gb = cyl(&mut bld, "GearB", rb, ra + rb, wb);
    for (name, body) in [("ShaftA", ga), ("ShaftB", gb)] {
        let j = bld.add("revolute", name, 0.0, 0.0, &[]);
        bld.con(j, "A", body, "frame");
        bld.con(j, "B", gnd, "frame");
    }
    let gear = bld.add("gear_3d", "GearAB", 0.0, 0.0, &[("ra", n(ra)), ("rb", n(rb))]);
    bld.con(gear, "A", ga, "frame");
    bld.con(gear, "B", gb, "frame");
    bld.add("energy_probe", "Energy", 0.0, 0.0, &[]);
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 2.0;
    let r = run(&p, 0);
    for (name, w) in [("GearA", wa), ("GearB", wb)] {
        let x = last(&r, name, "angular velocity z");
        assert!(rel(x, w) < 5e-3, "{name}: ω = {x} vs {w}");
    }
    let ke = channel(&r, "Energy", "kinetic energy (bodies)");
    let drift = ke.iter().fold(0.0f64, |a, e| a.max((e - ke[0]).abs()));
    assert!(drift < 5e-3 * ke[0], "kinetic energy drifts by {drift} J of {}", ke[0]);
}
