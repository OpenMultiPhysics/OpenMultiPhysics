use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

fn block(c: [f64; 3], size: [f64; 3]) -> GeomOp {
    GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) }
}

fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Rod with a bored eye at the pivot and the payload disc at its lower end.
fn rod_asset() -> GeometryAsset {
    cad_csg(
        "Rod",
        vec![
            ("Bar", Union, block([0.0; 3], [0.03, 0.02, 1.0])),
            ("Pivot eye", Union, rod([0.0, -0.012, 0.5], [0.0, 0.012, 0.5], 0.03)),
            ("Payload disc", Union, rod([0.0, -0.022, -0.5], [0.0, 0.022, -0.5], 0.09)),
            ("Pivot bore", Subtract, rod([0.0, -0.03, 0.5], [0.0, 0.03, 0.5], 0.0115)),
        ],
    )
}

/// Plank with a ball stud at its upper end.
fn plank_asset() -> GeometryAsset {
    let ball = GeomOp::Sphere { center: pv3([0.0, 0.0, 0.5]), radius: pnum(0.028) };
    cad_union(
        "Plank",
        vec![
            ("Board", block([0.0, 0.0, -0.025], [0.05, 0.05, 0.95])),
            ("Ball neck", rod([0.0, 0.0, 0.44], [0.0, 0.0, 0.5], 0.012)),
            ("Ball", ball),
        ],
    )
}

/// Socket of the ball, open downward, on an arm and a floor column beside the swing plane; the origin is the ball centre.
fn socket_asset() -> GeometryAsset {
    let sphere = |r: f64| GeomOp::Sphere { center: pv3([0.0; 3]), radius: pnum(r) };
    cad_csg(
        "SocketStand",
        vec![
            ("Housing", Union, sphere(0.048)),
            ("Arm", Union, block([-0.095, 0.0, 0.028], [0.13, 0.04, 0.024])),
            ("Cavity", Subtract, sphere(0.03)),
            ("Mouth", Subtract, block([0.0, 0.0, -0.045], [0.11, 0.11, 0.06])),
            ("Column", Union, block([-0.17, 0.0, -0.57], [0.05, 0.06, 1.24])),
            ("Foot plate", Union, block([-0.17, 0.0, -1.2], [0.2, 0.24, 0.02])),
        ],
    )
}

/// The track of the spline guide: a round wire bent to the arc of radius `r` that the nine points lie on, on two posts.
fn arc_asset(r: f64) -> GeometryAsset {
    let (x, z) = (r * 60f64.to_radians().sin(), r - r * 60f64.to_radians().cos());
    let arc =
        GeomOp::Torus { center: pv3([0.0, 0.0, r]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(r), minor: pnum(0.008) };
    let mut shapes =
        vec![("Ring", Union, arc), ("Trim above the arc ends", Subtract, block([0.0, 0.0, z + 0.51], [1.2, 0.1, 1.0]))];
    for (names, px) in [(["Left stub", "Left post"], -x), (["Right stub", "Right post"], x)] {
        shapes.push((names[0], Union, rod([px, 0.005, z], [px, -0.065, z], 0.008)));
        shapes.push((names[1], Union, rod([px, -0.06, -0.07], [px, -0.06, z], 0.012)));
    }
    shapes.push(("Base bar", Union, block([0.0, -0.06, -0.08], [1.0, 0.08, 0.025])));
    cad_csg("TrackArc", shapes)
}

/// Four small mechanisms: a pendulum with an added payload inertia, a planar link (orthogonal axes), a bead on a spline guide and a screw.
pub fn build() -> Project {
    let mut b = B::new(
        "Added inertia, orthogonal link, spline guide and screw",
        "Four independent one-body mechanisms (gravity -z, dt = 1 ms, linearized Euler implicit). Each is held by a joint with an unwired interface B, which is attached to the ground.\n\
         1. Physical pendulum with an 'Added Inertia' load: a 1 m, 2 kg rod hangs from a revolute joint at its end; a payload of 1 kg is added 0.5 m below the rod's centre of mass (the added inertia has mass but no weight, and its inertia about the rod's centre of mass is m d^2 = 0.25 kg m2). The inertia about the pivot is I = m L^2 / 12 + 2 (0.5)^2 + 1 (1.0)^2 = 1.6667 kg m2 and the restoring torque is the rod's weight only, 2 g (0.5), so for small swings T = 2 pi sqrt(I / (m g d)) = 2.590 s (run: 2.5905 s, the 0.2 rad amplitude lengthens it by 0.3 %).\n\
         2. Planar pendulum from a spherical joint plus an 'Orthogonal Axes' link (the z axis of the plank stays perpendicular to the x axis of the ground, one constraint): the 1 m, 1 kg plank swings only in the y-z plane although a steady 2 N side force pushes it along x at its lower end, which the link resists with a constraint torque about y of 2 N m (run: 2.03 N m peak). The spherical joint and the link leave the spin of the plank about its own long axis free, so its angular speed channel includes that spin. Check: the plank's x stays 0 (run: below 2e-15 m) and its period is 2 pi sqrt(I / (m g d)) = 2 pi sqrt((1/3) / (g 0.5)) = 1.638 s (run: 1.6380 s).\n\
         3. Bead on a 'Point on Spline' guide: a cubic B-spline through nine points of a circular arc, R = 0.5 m, from -60 to +60 degrees (listed in the guide's attributes). The 0.5 kg bead starts at rest at the left end, 0.25 m above the lowest point, so its speed at the bottom is sqrt(2 g R (1 - cos 60 deg)) = 2.215 m/s (run: 2.190 m/s; the spline through nine points is a slightly flatter curve than the circle).\n\
         4. Nut on a 'Screw' joint with pitch p = 10 mm: the nut (1 kg, 0.001 kg m2 about the axis) falls along the screw axis while it spins; energy m g dz = (m/2) dz'^2 + (I/2) (2 pi dz' / p)^2 gives a = g / (1 + I (2 pi / p)^2 / m) = 0.024786 m/s2, so z(2 s) = -a (2)^2 / 2 = -49.57 mm (run: -49.60 mm) and z(6 s) = -446 mm at the end of the run; the nut turns 1 revolution per 10 mm of travel.\n\
         The guides are drawn as fixed bodies: pin stand, ball socket, arc wire on posts, and an imported lead screw with an imported flanged nut.",
    );

    // 1 pendulum with an added inertia
    let rod = b.add(
        "body",
        "Rod",
        300.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(1.0 / 6.0, 1.0 / 6.0, 0.001)),
            ("pos", v3(0.0, 0.0, -0.5)),
            ("angvel", v3(0.0, 0.5, 0.0)),
            ("vel", v3(-0.25, 0.0, 0.0)),
        ],
    );
    b.set_geom(rod, rod_asset());
    let pivot = b.add("revolute", "Pivot", 560.0, 80.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(pivot, "A", rod, "frame");
    let payload = b.add(
        "added_inertia",
        "Payload",
        60.0,
        80.0,
        &[("mass", n(1.0)), ("offset", v3(0.0, 0.0, -0.5)), ("ixx", v3(0.25, 0.25, 0.0))],
    );
    b.con(payload, "body", rod, "frame");

    // 2 planar pendulum by an orthogonal link
    let y2 = 3.0;
    let plank = b.add(
        "body",
        "Plank",
        300.0,
        210.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(1.0 / 12.0, 1.0 / 12.0, 0.0005)),
            ("pos", v3(0.0, y2, -0.5)),
            ("angvel", v3(0.3, 0.0, 0.0)),
            ("vel", v3(0.0, 0.15, 0.0)),
        ],
    );
    b.set_geom(plank, plank_asset());
    let ball = b.add("spherical", "Ball", 560.0, 180.0, &[("pos", v3(0.0, y2, 0.0))]);
    b.con(ball, "A", plank, "frame");
    let plane = b.add("orthogonal", "Plane", 560.0, 250.0, &[("pos", v3(0.0, y2, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(plane, "A", plank, "frame");
    let side = b.add(
        "force",
        "Side",
        60.0,
        210.0,
        &[("type", ch("Force")), ("dir", v3(2.0, 0.0, 0.0)), ("point", v3(0.0, y2, -1.0))],
    );
    b.con(side, "to", plank, "frame");

    // 3 bead on a spline
    let y3 = 6.0;
    let r = 0.5f64;
    let pts: Vec<(f64, f64)> = (-4..=4)
        .map(|k| {
            let a = (15.0 * k as f64).to_radians();
            (r * a.sin(), r - r * a.cos())
        })
        .collect();
    let text = pts.iter().map(|(x, z)| format!("{:.6} {:.1} {:.6}", x, y3, z)).collect::<Vec<_>>().join("; ");
    let bead = b.add(
        "body",
        "Bead",
        300.0,
        340.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(0.5)),
            ("inertia", v3(1e-3, 1e-3, 1e-3)),
            ("pos", v3(pts[0].0, y3, pts[0].1)),
        ],
    );
    b.set_geom(bead, sphere_asset("Bead", [0.0; 3], 0.03));
    let track =
        b.add("point_spline", "Track", 560.0, 340.0, &[("pa", v3(pts[0].0, y3, pts[0].1)), ("points", txt(&text))]);
    b.con(track, "A (follower)", bead, "frame");
    let ground = b.add("ground", "Ground", 800.0, 380.0, &[]);
    b.con(track, "B (curve)", ground, "frame");

    // 4 screw
    let y4 = 9.0;
    let nut = b.add(
        "body",
        "Nut",
        300.0,
        470.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.001, 0.001, 0.001)),
            ("pos", v3(0.0, y4, 0.0)),
        ],
    );
    import_step(&mut b, nut, "joint_flange_nut");
    let thread = b.add(
        "screw",
        "Thread",
        560.0,
        470.0,
        &[("pos", v3(0.0, y4, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("pitch", n(0.01))],
    );
    b.con(thread, "A", nut, "frame");

    let pin_stand = b.add("body", "PivotStand", 800.0, 80.0, &[("fixed", yes())]);
    b.p.comp_mut(pin_stand).unwrap().material = Some("steel_s355".into());
    import_step(&mut b, pin_stand, "joint_pin_stand_1200");
    let socket = b.add("body", "SocketStand", 800.0, 180.0, &[("fixed", yes()), ("pos", v3(0.0, y2, 0.0))]);
    b.p.comp_mut(socket).unwrap().material = Some("steel_s355".into());
    b.set_geom(socket, socket_asset());
    let arc = b.add("body", "TrackArc", 800.0, 300.0, &[("fixed", yes()), ("pos", v3(0.0, y3, 0.0))]);
    b.p.comp_mut(arc).unwrap().material = Some("steel_s355".into());
    b.set_geom(arc, arc_asset(r));
    let screw = b.add("body", "LeadScrew", 800.0, 470.0, &[("fixed", yes()), ("pos", v3(0.0, y4, 0.0))]);
    b.p.comp_mut(screw).unwrap().material = Some("steel_s355".into());
    import_step(&mut b, screw, "joint_lead_screw");

    let s = &mut b.p.study;
    s.t_end = 6.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
