use crate::prelude::*;

/// Slender bar with the pivot eye at its upper end (local z = 0.3 m) and the pivot pin, axis y.
fn pendulum_asset() -> GeometryAsset {
    let y_cyl =
        |z: f64, h: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, -h, z]), b: pv3([0.0, h, z]), radius: pnum(r) };
    let bar = GeomOp::Box { center: pv3([0.0; 3]), size: pv3([0.03, 0.02, 0.6]), rot_deg: pv3([0.0; 3]) };
    cad_union(
        "Pendulum",
        vec![
            ("Bar", bar),
            ("Pivot eye", y_cyl(0.3, 0.018, 0.03)),
            ("End boss", y_cyl(-0.3, 0.014, 0.022)),
            ("Pivot pin", y_cyl(0.3, 0.028, 0.01)),
        ],
    )
}

/// Slotted rail along x at z = 0.2 m (the line of the translation), on two columns behind the swing plane.
fn rail_asset() -> GeometryAsset {
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![
        ("Front flange", bx([-0.15, 0.04, 0.2], [0.66, 0.016, 0.03])),
        ("Rear flange", bx([-0.15, -0.04, 0.2], [0.66, 0.016, 0.03])),
    ];
    for (names, x) in [
        (["Left end", "Left arm", "Left column", "Left foot"], -0.49),
        (["Right end", "Right arm", "Right column", "Right foot"], 0.19),
    ] {
        shapes.push((names[0], bx([x, 0.0, 0.2], [0.04, 0.096, 0.04])));
        shapes.push((names[1], bx([x, -0.07, 0.2], [0.04, 0.07, 0.04])));
        shapes.push((names[2], bx([x, -0.105, -0.26], [0.045, 0.045, 0.96])));
        shapes.push((names[3], bx([x, -0.105, -0.74], [0.16, 0.16, 0.02])));
    }
    cad_union("Rail", shapes)
}

pub fn build() -> Project {
    let mut b = B::new(
        "Revolute-translational joint",
        "After demo_MBS_rev_trans: a pendulum hinged to a slider by a ChLinkRevoluteTranslational: revolute on the pendulum, a 0.2 m massless link, translation along X on the ground side (the line z = 0.2 m). Released 30° from the vertical, it swings while its pivot slides: no horizontal force acts, so the center of mass keeps its x = −0.15 m and only the pivot moves. The fixed slotted rail marks the line of the translation.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let pend = b.add(
        "body",
        "Pendulum",
        400.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.3616 / 12.0, 0.3616 / 12.0, 0.0032 / 12.0)),
            ("pos", v3(-0.15, 0.0, -0.259_807_621_135_331_6)),
            ("rot", v3(0.0, 30.0, 0.0)),
        ],
    );
    b.set_geom(pend, pendulum_asset());
    let rt = b.add(
        "rev_trans",
        "RevTrans",
        300.0,
        220.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, 0.2)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("dir_x", v3(1.0, 0.0, 0.0)),
        ],
    );
    b.con(rt, "A", pend, "frame");
    b.con(rt, "B", gnd, "frame");
    let rail = b.add("body", "Rail", 80.0, 160.0, &[("fixed", yes())]);
    b.p.comp_mut(rail).unwrap().material = Some("steel_s355".into());
    b.set_geom(rail, rail_asset());
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
