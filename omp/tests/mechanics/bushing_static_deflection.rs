//! Static deflection on a generic bushing: a body hanging on a bushing sags by m·g/k_z and turns
//! by T/k_rz under a moment T about the vertical axis.

use crate::common::*;

#[test]
fn bushing_static_deflection() {
    let (m, kz, krz, t, g) = (2.0, 1.0e4, 100.0, 5.0, 9.81);
    let mut bld = B::new("bushing", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let blk = bld.add(
        "body",
        "Block",
        100.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m)), ("pos", v3(0.0, 0.0, 1.0))],
    );
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let bu = bld.add(
        "bushing",
        "Mount",
        50.0,
        0.0,
        &[
            ("pos", v3(0.0, 0.0, 1.0)),
            ("kt", v3(1e6, 1e6, kz)),
            ("kr", v3(1e4, 1e4, krz)),
            ("ct", v3(10.0, 10.0, 10.0)),
            ("cr", v3(1.0, 1.0, 1.0)),
        ],
    );
    let mo = bld.add("force", "Twist", 150.0, 0.0, &[("type", ch("Moment")), ("dir", v3(0.0, 0.0, t))]);
    bld.con(bu, "A", blk, "frame");
    bld.con(bu, "B", gnd, "frame");
    bld.con(mo, "to", blk, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0, 0.0, -g];
    let r = run(&p, 0);
    let dz = last(&r, "Block", "position z") - 1.0;
    let yaw = last(&r, "Block", "orientation yaw (Z)").to_radians();
    assert!(rel(dz, -m * g / kz) < 1e-2, "sag {dz} vs {}", -m * g / kz);
    assert!(rel(yaw, t / krz) < 1e-2, "twist {yaw} rad vs {}", t / krz);
}
