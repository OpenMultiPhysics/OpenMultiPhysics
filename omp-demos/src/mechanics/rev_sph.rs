use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Flat crank with a hinge boss at the frame and an eye with a short pin at the tip.
fn crank_asset() -> GeometryAsset {
    let y_cyl =
        |x: f64, h: f64, r: f64| GeomOp::Cylinder { a: pv3([x, -h, 0.0]), b: pv3([x, h, 0.0]), radius: pnum(r) };
    let bar = GeomOp::Box { center: pv3([0.0; 3]), size: pv3([0.4, 0.024, 0.032]), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Crank",
        vec![
            ("Arm", Union, bar),
            ("Hinge boss", Union, y_cyl(-0.2, 0.018, 0.03)),
            ("Tip eye", Union, y_cyl(0.2, 0.018, 0.022)),
            ("Hinge bore", Subtract, y_cyl(-0.2, 0.03, 0.0115)),
            ("Tip pin", Union, y_cyl(0.2, 0.028, 0.008)),
        ],
    )
}

/// Spherical bob with the neck that takes the rod end.
fn bob_asset() -> GeometryAsset {
    let neck = GeomOp::Cylinder { a: pv3([0.0, 0.0, 0.065]), b: pv3([0.0, 0.0, 0.098]), radius: pnum(0.022) };
    let ball = GeomOp::Sphere { center: pv3([0.0; 3]), radius: pnum(0.08) };
    cad_union("Pendulum", vec![("Bob", ball), ("Rod socket", neck)])
}

pub fn build() -> Project {
    let mut b = B::new(
        "Revolute-spherical joint",
        "After demo_MBS_rev_sph: a crank on a revolute joint is linked to a pendulum by a ChLinkRevoluteSpherical (massless rod with a revolute end on the crank and a spherical end on the pendulum). Checks: the link keeps its length, so the pendulum centre stays 0.600 m from the crank tip (run: error below 6e-5 m) and in the x-z plane (|y| < 1e-15 m); the total mechanical energy, -11.77 J at the start, stays within 0.04 J over the 4 s. The crank and the bob are built from features; the crank turns on the pin of a floor stand.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let crank = b.add(
        "body",
        "Crank",
        300.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.64)),
            ("inertia", v3(0.64 * 0.0032 / 12.0, 0.64 * 0.1616 / 12.0, 0.64 * 0.1616 / 12.0)),
            ("pos", v3(0.2, 0.0, 0.0)),
        ],
    );
    b.set_geom(crank, crank_asset());
    let pend = b.add(
        "body",
        "Pendulum",
        600.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.00512, 0.00512, 0.00512)),
            ("pos", v3(0.4, 0.0, -0.6)),
        ],
    );
    b.set_geom(pend, bob_asset());
    let h = b.add("revolute", "CrankHinge", 300.0, 240.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let rs = b.add(
        "rev_sph",
        "Link",
        450.0,
        200.0,
        &[("pa", v3(0.4, 0.0, 0.0)), ("pb", v3(0.4, 0.0, -0.6)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    b.con(h, "A", crank, "frame");
    b.con(h, "B", gnd, "frame");
    b.con(rs, "A", crank, "frame");
    b.con(rs, "B", pend, "frame");
    let stand = b.add("body", "CrankStand", 80.0, 160.0, &[("fixed", yes())]);
    b.p.comp_mut(stand).unwrap().material = Some("steel_s355".into());
    import_step(&mut b, stand, "joint_pin_stand_750");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
