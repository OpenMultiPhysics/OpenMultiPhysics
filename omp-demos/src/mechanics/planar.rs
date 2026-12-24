use crate::prelude::*;

/// Round puck with an off-centre marker that shows its spin, and the boss that holds the spring.
fn puck_asset() -> GeometryAsset {
    let z_cyl = |x: f64, z0: f64, z1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([x, 0.0, z0]),
        b: pv3([x, 0.0, z1]),
        radius: pnum(r),
    };
    cad_union(
        "Puck",
        vec![
            ("Disc", z_cyl(0.0, -0.025, 0.025, 0.07)),
            ("Spin marker", z_cyl(0.045, 0.02, 0.036, 0.016)),
            ("Spring boss", z_cyl(0.0, 0.02, 0.04, 0.012)),
        ],
    )
}

/// Level round table under the plane of motion with the spring anchor pin at its centre.
fn table_asset() -> GeometryAsset {
    let z_cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_union(
        "Table",
        vec![
            ("Table top", z_cyl(-0.047, -0.027, 0.75)),
            ("Pedestal", z_cyl(-0.5, -0.04, 0.09)),
            ("Foot disc", z_cyl(-0.52, -0.495, 0.35)),
            ("Anchor pin", z_cyl(-0.03, 0.03, 0.012)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Planar joint",
        "After demo_MBS_planar: a block constrained to slide and rotate in the XY plane (ChLinkMatePlanar), pulled by a spring (k = 50 N/m, c = 0.5 N s/m, free length 0.4 m) between the puck and a ground anchor 0.6 m away. Checks: the spring force is central about its ground anchor and the joint is frictionless, so the puck's angular momentum about the anchor m (x vy - y vx) stays 0.5 m/s * 0.6 m * 1 kg = 0.3 kg m^2/s (run: 0.30000 over the 5 s), the spin stays 3 rad/s, the puck stays in the plane (z = 0), and the energy, 1.125 J at the start (spring 1.0 J, kinetic 0.125 J), only falls through the spring damper (0.34 J at 5 s). The puck is drawn as a round puck with a marker that shows the spin, over a fixed table with the anchor pin.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let blk = b.add(
        "body",
        "Puck",
        400.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.0125 / 12.0, 0.0425 / 12.0, 0.05 / 12.0)),
            ("pos", v3(0.3, 0.0, 0.0)),
            ("vel", v3(0.0, 0.5, 0.0)),
            ("angvel", v3(0.0, 0.0, 3.0)),
        ],
    );
    b.set_geom(blk, puck_asset());
    let pj = b.add("planar", "Plane", 260.0, 200.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let sp1 = b.add(
        "tsda",
        "SpringA",
        560.0,
        160.0,
        &[("pa", v3(0.3, 0.0, 0.0)), ("pb", v3(-0.3, 0.0, 0.0)), ("k", n(50.0)), ("c", n(0.5)), ("l0", n(0.4))],
    );
    b.con(pj, "A", blk, "frame");
    b.con(pj, "B", gnd, "frame");
    b.con(sp1, "A", blk, "frame");
    b.con(sp1, "B", gnd, "frame");
    let table = b.add("body", "Table", 80.0, 160.0, &[("fixed", yes()), ("pos", v3(-0.3, 0.0, 0.0))]);
    b.p.comp_mut(table).unwrap().material = Some("steel_s355".into());
    b.set_geom(table, table_asset());
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
