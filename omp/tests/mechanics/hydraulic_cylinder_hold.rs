//! A hydraulic cylinder (ChHydraulicActuator2) holds a 500 kg mass with its valve closed. Given the
//! initial load f0 = m·g, the piston-side pressure is set so that p1·A1 − p2·A2 = m·g
//! (A1 = π·D²/4, A2 = π·(D² − d²)/4): the actuator force stays m·g and the mass does not move.

use crate::common::*;

#[test]
fn hydraulic_cylinder_hold() {
    let (m, g) = (500.0, 9.81);
    let (dp, dr) = (0.1, 0.05);
    let mut bld = B::new("hydraulic hold", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let mass = bld.add(
        "body",
        "Mass",
        100.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m)), ("pos", v3(0.0, 0.0, 0.5))],
    );
    bld.set_geom(mass, box_asset("Mass", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let guide = bld.add("prismatic", "Guide", 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let cyl = bld.add(
        "hydraulic_actuator",
        "Cylinder",
        0.0,
        100.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, 0.5)),
            ("f0", n(m * g)),
            ("piston_d", n(dp)),
            ("rod_d", n(dr)),
            ("input", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    bld.con(guide, "A", mass, "frame");
    bld.con(guide, "B", gnd, "frame");
    bld.con(cyl, "A", gnd, "frame");
    bld.con(cyl, "B", mass, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0, 0.0, -g];
    p.study.t_end = 2.0;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.max_iters = 50;
    p.study.tol = 1e-4;
    let r = run(&p, 0);
    let pi = std::f64::consts::PI;
    let (a1, a2) = (pi * dp * dp / 4.0, pi * (dp * dp - dr * dr) / 4.0);
    let force = channel(&r, "Cylinder", "actuator force");
    let (p1, p2) = (channel(&r, "Cylinder", "chamber pressure 1"), channel(&r, "Cylinder", "chamber pressure 2"));
    let z = channel(&r, "Mass", "position z");
    let drift = z.iter().fold(0.0f64, |a, x| a.max((x - 0.5).abs()));
    assert!(drift < 1e-3, "the mass moves by {drift} m");
    assert!(
        rel(force[0], m * g) < 1e-2 && rel(*force.last().unwrap(), m * g) < 1e-2,
        "actuator force {} … {} vs {}",
        force[0],
        force.last().unwrap(),
        m * g
    );
    let k = r.time.len() - 1;
    assert!(rel(p1[k] * a1 - p2[k] * a2, m * g) < 1e-2, "p1·A1 − p2·A2 = {}", p1[k] * a1 - p2[k] * a2);
}
