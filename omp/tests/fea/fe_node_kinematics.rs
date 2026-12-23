//! Velocity and acceleration outputs of FE nodes: an unsupported flexible beam falling under
//! gravity moves as a rigid body, so every node has v_z = −g·t and a_z = −g.

use crate::common::*;

#[test]
fn fe_node_kinematics() {
    let mut bld = B::new("falling beam", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(0.1)),
            ("min_size", n(0.1)),
            ("wy", n(0.01)),
            ("wz", n(0.01)),
            ("E", n(2e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(true)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.2;
    p.study.dt = 1e-3;
    let g = p.study.gravity[2];
    let r = run(&p, 0);
    let t = *r.time.last().unwrap();
    for (what, got, exact) in [
        ("v_z", last(&r, "Beam", "end B velocity z"), g * t),
        ("a_z", last(&r, "Beam", "end B acceleration z"), g),
        ("|a|", last(&r, "Beam", "end B acceleration |a|"), g.abs()),
    ] {
        assert_rel_below(got, exact, 0.02, &format!("{what}: vs exact"));
    }
}
