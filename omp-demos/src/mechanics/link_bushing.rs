use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Floor stand carrying a rubber bushing: a split outer sleeve around a rubber ring and the pin, axis y.
fn bushing_stand_asset() -> GeometryAsset {
    let y_cyl =
        |y0: f64, y1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, y0, 0.0]), b: pv3([0.0, y1, 0.0]), radius: pnum(r) };
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let ring = GeomOp::Torus {
        center: pv3([0.0, -0.028, 0.0]),
        axis: pv3([0.0, 1.0, 0.0]),
        major: pnum(0.03),
        minor: pnum(0.012),
    };
    cad_csg(
        "BushingStand",
        vec![
            ("Foot plate", Union, bx([0.0, -0.115, -0.74], [0.24, 0.16, 0.02])),
            ("Column", Union, bx([0.0, -0.105, -0.35], [0.06, 0.05, 0.78])),
            ("Outer sleeve", Union, y_cyl(-0.085, -0.03, 0.058)),
            ("Sleeve bore", Subtract, y_cyl(-0.06, -0.02, 0.042)),
            ("Rubber ring", Union, ring),
            ("Rubber core", Union, y_cyl(-0.065, -0.022, 0.024)),
            ("Pin", Union, y_cyl(-0.04, 0.03, 0.011)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Bushings",
        "After demo_MBS_link_bushing: two identical pendulums, one on a kinematic revolute joint and one on a compliant bushing (ChLoadBodyBodyBushingGeneric) that is soft about the hinge axis and stiff otherwise. Check: released horizontally, the 1 kg, 0.6 m rod (I = m (L^2 + a^2) / 12 + m (L / 2)^2 = 0.1202 kg m^2 about the hinge) reaches the bottom with omega = sqrt(m g L / I) = 7.00 rad/s after T/4 = 0.375 s (T = 1.499 s, large-amplitude pendulum); run: 6.997 rad/s at 0.375 s for the revolute pendulum, 6.94 rad/s at 0.373 s for the bushing pendulum, which then drifts from it as the bushing (1e5 N/m) gives slightly. Both rods are the same imported bar with an eye; the revolute rod hangs on a pin bearing, the other on a rubber bushing.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let p1 = b.add(
        "body",
        "KinematicPendulum",
        340.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.005 / 12.0, 0.3625 / 12.0, 0.3625 / 12.0)),
            ("pos", v3(0.3, 0.0, 0.0)),
        ],
    );
    let pend_geom = import_step(&mut b, p1, "joint_eye_link_600");
    let p2 = b.add(
        "body",
        "BushingPendulum",
        640.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.005 / 12.0, 0.3625 / 12.0, 0.3625 / 12.0)),
            ("pos", v3(0.3, 0.5, 0.0)),
        ],
    );
    b.bind_geom(p2, pend_geom);
    let r = b.add("revolute", "Revolute", 340.0, 240.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let bu = b.add(
        "bushing",
        "Bushing",
        640.0,
        240.0,
        &[
            ("pos", v3(0.0, 0.5, 0.0)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("kt", v3(1e5, 1e5, 1e5)),
            ("ct", v3(100.0, 100.0, 100.0)),
            ("kr", v3(1e3, 1e3, 0.0)),
            ("cr", v3(1.0, 1.0, 0.0)),
        ],
    );
    b.con(r, "A", p1, "frame");
    b.con(r, "B", gnd, "frame");
    b.con(bu, "A", p2, "frame");
    b.con(bu, "B", gnd, "frame");
    let st1 = b.add("body", "HingeStand", 80.0, 80.0, &[("fixed", yes())]);
    b.p.comp_mut(st1).unwrap().material = Some("steel_s355".into());
    import_step(&mut b, st1, "joint_pin_stand_750");
    let st2 = b.add("body", "BushingStand", 840.0, 160.0, &[("fixed", yes()), ("pos", v3(0.0, 0.5, 0.0))]);
    b.p.comp_mut(st2).unwrap().material = Some("steel_s355".into());
    b.set_geom(st2, bushing_stand_asset());
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
