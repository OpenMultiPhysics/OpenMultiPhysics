use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Flat bar with a hub at the hinge end (local x = -0.25 m), turning in the horizontal plane.
fn bar_asset() -> GeometryAsset {
    let z_cyl =
        |x: f64, h: f64, r: f64| GeomOp::Cylinder { a: pv3([x, 0.0, -h]), b: pv3([x, 0.0, h]), radius: pnum(r) };
    let arm = GeomOp::Box { center: pv3([-0.0075, 0.0, 0.0]), size: pv3([0.485, 0.04, 0.025]), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Bar",
        vec![
            ("Arm", Union, arm),
            ("Hub", Union, z_cyl(-0.25, 0.022, 0.045)),
            ("End cap", Union, z_cyl(0.235, 0.0125, 0.02)),
            ("Hub bore", Subtract, z_cyl(-0.25, 0.03, 0.0115)),
        ],
    )
}

/// Spring housing with the torsion coil and the hinge pin on a floor post; the origin is on the hinge axis.
fn stand_asset() -> GeometryAsset {
    let z_cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    let mut shapes = vec![
        ("Foot disc", z_cyl(-0.37, -0.35, 0.1)),
        ("Post", z_cyl(-0.355, -0.09, 0.025)),
        ("Spring housing", z_cyl(-0.1, -0.075, 0.062)),
        ("Hinge pin", z_cyl(-0.08, 0.03, 0.011)),
        ("Pin collar", z_cyl(0.022, 0.034, 0.018)),
    ];
    for (name, z) in [("Coil 1", -0.069), ("Coil 2", -0.058), ("Coil 3", -0.047), ("Coil 4", -0.036)] {
        let coil = GeomOp::Torus {
            center: pv3([0.0, 0.0, z]),
            axis: pv3([0.0, 0.0, 1.0]),
            major: pnum(0.038),
            minor: pnum(0.0055),
        };
        shapes.push((name, coil));
    }
    shapes.push(("Coil seat", z_cyl(-0.032, -0.024, 0.048)));
    shapes.push(("Coil core", z_cyl(-0.075, -0.03, 0.028)));
    cad_union("SpringStand", shapes)
}

pub fn build() -> Project {
    let mut b = B::new(
        "Rotational spring",
        "After demo_MBS_rot_spring: a bar on a revolute joint with a rotational spring-damper (ChLinkRSDA) oscillates about its rest angle: started at 3 rad/s (with the matching hinge-consistent velocity), it swings ±0.27 rad at √(k/J)/2π = 1.74 Hz (J = 0.0835 kg·m² about the hinge). The hinge post carries the torsion coil under the hub of the bar.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let bar = b.add(
        "body",
        "Bar",
        380.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.005 / 12.0, 0.2525 / 12.0, 0.2525 / 12.0)),
            ("pos", v3(0.25, 0.0, 0.0)),
            ("vel", v3(0.0, 0.75, 0.0)),
            ("angvel", v3(0.0, 0.0, 3.0)),
        ],
    );
    b.set_geom(bar, bar_asset());
    let rv = b.add("revolute", "Hinge", 240.0, 240.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let rs = b.add(
        "rsda",
        "TorsionSpring",
        520.0,
        240.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("k", n(10.0)), ("c", n(0.05))],
    );
    b.con(rv, "A", bar, "frame");
    b.con(rv, "B", gnd, "frame");
    b.con(rs, "A", bar, "frame");
    b.con(rs, "B", gnd, "frame");
    let stand = b.add("body", "SpringStand", 80.0, 160.0, &[("fixed", yes())]);
    b.p.comp_mut(stand).unwrap().material = Some("steel_s355".into());
    b.set_geom(stand, stand_asset());
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
