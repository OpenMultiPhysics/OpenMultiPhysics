//! Rack and pinion: a pinion turned at ω by a speed motor drives a rack on a prismatic guide at
//! v = ω·R (rolling of the pitch circle on the pitch line).

use crate::common::*;

#[test]
fn rack_pinion_kinematics() {
    let (w, r) = (2.0, 0.05);
    let mut bld = B::new("rack and pinion", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let pin = bld.add("body", "Pinion", 100.0, 0.0, &[("density", n(7800.0))]);
    bld.set_geom(pin, cyl_asset("Pinion", [0.0, 0.0, -0.01], [0.0, 0.0, 0.01], r));
    // the rack's center lies on the side of the pinion where the teeth mesh (below it)
    let rack = bld.add("body", "Rack", 200.0, 0.0, &[("density", n(7800.0)), ("pos", v3(0.0, -r - 0.025, 0.0))]);
    bld.set_geom(rack, box_asset("Rack", [0.0; 3], [1.0, 0.05, 0.02], [0.0; 3]));
    let mot = bld.add(
        "motor_rot",
        "Motor",
        100.0,
        100.0,
        &[
            ("mode", ch("Speed")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: w })),
        ],
    );
    let guide =
        bld.add("prismatic", "Guide", 200.0, 100.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(1.0, 0.0, 0.0))]);
    let rp = bld.add(
        "rack_pinion",
        "Mesh",
        150.0,
        50.0,
        &[
            ("radius", n(r)),
            ("pinion_pos", v3(0.0, 0.0, 0.0)),
            ("pinion_axis", v3(0.0, 0.0, 1.0)),
            ("rack_dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    bld.con(mot, "rotor", pin, "frame");
    bld.con(mot, "stator", gnd, "frame");
    bld.con(guide, "A", rack, "frame");
    bld.con(guide, "B", gnd, "frame");
    bld.con(rp, "pinion", pin, "frame");
    bld.con(rp, "rack", rack, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    let r_ = run(&p, 0);
    // the pitch point of the pinion (below its center) moves along +x at ω·R
    let v = last(&r_, "Rack", "velocity x");
    let x = last(&r_, "Rack", "position x");
    assert!(rel(v, w * r) < 5e-3, "rack speed {v} vs {}", w * r);
    assert!(rel(x, w * r * 1.0) < 1e-2, "rack travel {x} vs {}", w * r);
}
