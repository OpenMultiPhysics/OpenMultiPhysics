use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Cosine and sine of the 30 degree incline of the first two mechanisms.
const INCLINE: (f64, f64) = (0.866_025_403_784_438_6, 0.5);

/// Point at distance `s` along the incline and `h` normal to it from the origin, at the given `y`.
fn incline(s: f64, h: f64, y: f64) -> [f64; 3] {
    [INCLINE.0 * s + INCLINE.1 * h, y, INCLINE.0 * h - INCLINE.1 * s]
}

fn block(c: [f64; 3], size: [f64; 3]) -> GeomOp {
    GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) }
}

fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Collar bored for the wire it slides on.
fn bead_asset() -> GeometryAsset {
    cad_csg(
        "Bead",
        vec![
            ("Collar", Union, rod(incline(-0.06, 0.0, 0.0), incline(0.06, 0.0, 0.0), 0.08)),
            ("Bore", Subtract, rod(incline(-0.1, 0.0, 0.0), incline(0.1, 0.0, 0.0), 0.022)),
        ],
    )
}

/// Disc lying flat on the incline.
fn puck_asset() -> GeometryAsset {
    cad_union(
        "Puck",
        vec![
            ("Disc", rod(incline(0.0, -0.02, 0.0), incline(0.0, 0.02, 0.0), 0.12)),
            ("Grip", rod(incline(0.0, 0.0, 0.0), incline(0.0, 0.045, 0.0), 0.04)),
        ],
    )
}

/// Straight wire of the bead from s = -0.4 m to 10.3 m with a stop collar at each end, in the plane y = 2 m.
fn wire_asset() -> GeometryAsset {
    cad_union(
        "BeadRail",
        vec![
            ("Wire", rod(incline(-0.4, 0.0, 2.0), incline(10.3, 0.0, 2.0), 0.02)),
            ("Upper collar", rod(incline(-0.4, 0.0, 2.0), incline(-0.34, 0.0, 2.0), 0.06)),
            ("Lower collar", rod(incline(10.24, 0.0, 2.0), incline(10.3, 0.0, 2.0), 0.06)),
        ],
    )
}

/// Sloping plate under the puck, with a lip at the upper end.
fn plane_asset() -> GeometryAsset {
    let plate = GeomOp::Box {
        center: pv3(incline(5.0, -0.035, 4.3)),
        size: pv3([10.8, 1.0, 0.03]),
        rot_deg: pv3([0.0, 30.0, 0.0]),
    };
    let lip = GeomOp::Box {
        center: pv3(incline(-0.38, -0.005, 4.3)),
        size: pv3([0.04, 1.0, 0.06]),
        rot_deg: pv3([0.0, 30.0, 0.0]),
    };
    cad_union("Incline", vec![("Plate", plate), ("Upper lip", lip)])
}

/// Cross-slide saddle of the Oldham joint: a tongue along x below and a tongue along y on top.
fn slide_asset() -> GeometryAsset {
    cad_union(
        "Slide",
        vec![
            ("Saddle", block([0.0; 3], [0.2, 0.2, 0.03])),
            ("Lower tongue", block([0.0, 0.0, -0.02], [0.24, 0.05, 0.015])),
            ("Upper tongue", block([0.0, 0.0, 0.02], [0.05, 0.24, 0.015])),
        ],
    )
}

/// Framed panel.
fn panel_asset() -> GeometryAsset {
    cad_csg(
        "Panel",
        vec![
            ("Frame", Union, block([0.0; 3], [0.32, 0.32, 0.036])),
            ("Upper pocket", Subtract, block([0.0, 0.0, 0.018], [0.26, 0.26, 0.024])),
            ("Lower pocket", Subtract, block([0.0, 0.0, -0.018], [0.26, 0.26, 0.024])),
            ("Rib", Union, block([0.0; 3], [0.29, 0.03, 0.028])),
        ],
    )
}

/// Carriage on four wheels.
fn carriage_asset() -> GeometryAsset {
    let wheel = |x: f64, y: f64| rod([x, y - 0.012, -0.025], [x, y + 0.012, -0.025], 0.025);
    cad_union(
        "Carriage",
        vec![
            ("Deck", block([0.0, 0.0, 0.015], [0.3, 0.16, 0.05])),
            ("Front left wheel", wheel(0.1, 0.09)),
            ("Front right wheel", wheel(0.1, -0.09)),
            ("Rear left wheel", wheel(-0.1, 0.09)),
            ("Rear right wheel", wheel(-0.1, -0.09)),
        ],
    )
}

/// Two rails with the top at z = 0.45 m on posts from z = 0.
fn track_asset() -> GeometryAsset {
    let mut shapes = vec![
        ("Left rail", block([0.55, 10.09, 0.44], [1.6, 0.024, 0.02])),
        ("Right rail", block([0.55, 9.91, 0.44], [1.6, 0.024, 0.02])),
    ];
    for (names, x) in [(["Near cross bar", "Near post"], -0.22), (["Far cross bar", "Far post"], 1.32)] {
        shapes.push((names[0], block([x, 10.0, 0.42], [0.06, 0.22, 0.025])));
        shapes.push((names[1], block([x, 10.0, 0.21], [0.05, 0.05, 0.42])));
    }
    cad_union("CarriageTrack", shapes)
}

/// Rod with an eye at each end; the end at the frame origin carries the pin and the rollers of the slot.
fn rod_asset() -> GeometryAsset {
    let y_cyl = |x: f64, h: f64, r: f64| rod([x, -h, 0.0], [x, h, 0.0], r);
    cad_union(
        "Rod",
        vec![
            ("Bar", block([0.0; 3], [1.0, 0.03, 0.036])),
            ("Slot end eye", y_cyl(-0.5, 0.02, 0.028)),
            ("Free end eye", y_cyl(0.5, 0.02, 0.028)),
            ("Roller pin", y_cyl(-0.5, 0.072, 0.01)),
            ("Left roller", rod([-0.5, 0.048, 0.0], [-0.5, 0.068, 0.0], 0.026)),
            ("Right roller", rod([-0.5, -0.068, 0.0], [-0.5, -0.048, 0.0], 0.026)),
        ],
    )
}

/// Channel rails along x that hold the rollers from above and below, with the end plates that join them.
fn slot_asset() -> GeometryAsset {
    let mut shapes = Vec::new();
    for (names, y) in [
        (["Left web", "Left upper flange", "Left lower flange"], 0.08),
        (["Right web", "Right upper flange", "Right lower flange"], -0.08),
    ] {
        shapes.push((names[0], block([0.5, y, 0.0], [1.44, 0.012, 0.085])));
        shapes.push((names[1], block([0.5, y * 0.8, 0.035], [1.44, 0.036, 0.016])));
        shapes.push((names[2], block([0.5, y * 0.8, -0.035], [1.44, 0.036, 0.016])));
    }
    shapes.push(("Near end plate", block([-0.23, 0.0, 0.0], [0.02, 0.18, 0.1])));
    shapes.push(("Far end plate", block([1.23, 0.0, 0.0], [0.02, 0.18, 0.1])));
    cad_union("SlotRail", shapes)
}

/// Six single-body mechanisms that each use one reduced-DOF lock joint (and a relative probe), integrated with Newmark.
pub fn build() -> Project {
    let mut b = B::new(
        "Lock-formulation joints: point-line, point-plane, Oldham, parallel, distance and revolute-prismatic",
        "Six independent one-body mechanisms, each held by one lock-formulation joint that removes only some of the six relative degrees of freedom (a joint with an unwired interface B is attached to the ground). Newmark integration, dt = 1 ms, gravity -z; the run lasts 2 s and the checks below quote the values at t = 1 s (read them from the time series). The joint axis is the z axis of the joint frame; for the axis (sin 30 deg, 0, cos 30 deg) the free x direction of the frame is (cos 30 deg, 0, -sin 30 deg), a 30 degree incline.\n\
         1. Bead on a 'Point on Line' joint along the 30 degree incline: accelerates at a = g sin 30 deg = 4.905 m/s2, so after 1 s it has moved s = a t^2 / 2 = 2.4525 m, i.e. x = s cos 30 deg = 2.124 m and z = -s sin 30 deg = -1.226 m (run: 2.1218 m, -1.2250 m); it keeps y = 2 m and does not rotate.\n\
         2. Puck on a 'Point on Plane' joint (plane normal = the same axis): the plane only keeps the puck's z in the joint frame, so it slides down the plane like the bead and also keeps its initial 0.3 m/s along y (y = 4.300 m at 1 s).\n\
         3. Slider on an 'Oldham coupling' (z and all rotations locked, x and y free) under a 1 N m twist about z: moves on at its initial (0.4, 0.2) m/s (x = 0.400 m, y = 6.200 m at 1 s), z stays 0, the yaw stays 0 and the joint carries the weight (|Fz| = 9.81 N) and the twist (Tz = 1.000 N m).\n\
         4. Panel on a 'Parallel axes' joint (the two axes stay parallel, translation free) under a 1 N m moment about x: falls freely, z = -g t^2 / 2 = -4.905 m at 1 s (run: -4.900 m), does not tilt, the joint carries Tx = 1.000 N m and no force.\n\
         5. Carriage on a 'Distance Along Axis' joint with distance 0 (the z of the two frames stay equal): keeps z = 0.5 m while it coasts at 0.5 m/s in x (x = 0.5 m at 1 s) and the joint carries Fz = m g = 9.81 N.\n\
         6. Rod (1 kg, 1 m, centre of mass 0.5 m from the end at the origin) on a 'Revolute-Prismatic' joint (rotation about y and translation along x free, so its end slides on a frictionless rail): there is no horizontal force, so the centre of mass falls straight down 0.5 m while the rod swings to the vertical, all its energy is rotation about the centre of mass, omega_max = sqrt(2 g (0.5) / (I/m)) = sqrt(12 g) = 10.849 rad/s (run: 10.848 rad/s). A relative probe between the far end of the rod and the point (1, 0, 0) measures the distance d(theta)^2 = 1.25 - 0.5 cos(theta) - 0.75 cos(theta)^2, whose maximum, at cos(theta) = -1/3, is 2/sqrt(3) = 1.1547 m (run: 1.1546 m).\n\
         The mechanisms are drawn with their guides as fixed bodies that take no part in the dynamics: bead collar on a wire, puck on a sloping plate, carriage on rails, rod rollers in a slotted rail.\n\
         Note: the distance joint holds with the body as frame A and the ground as frame B; with the roles exchanged a non-zero distance starts with a violation.",
    );
    let body = |b: &mut B,
                name: &str,
                y: f32,
                m: f64,
                i: (f64, f64, f64),
                pos: (f64, f64, f64),
                vel: Option<(f64, f64, f64)>|
     -> u32 {
        let mut p = vec![
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", v3(i.0, i.1, i.2)),
            ("pos", v3(pos.0, pos.1, pos.2)),
        ];
        if let Some(v) = vel {
            p.push(("vel", v3(v.0, v.1, v.2)));
        }
        b.add("body", name, 300.0, y, &p)
    };
    let phi = 30.0f64.to_radians();
    let ax = v3(phi.sin(), 0.0, phi.cos());
    let iso = (0.01, 0.01, 0.01);

    // 1 point on line
    let bead = body(&mut b, "Bead", 80.0, 1.0, iso, (0.0, 2.0, 0.0), None);
    b.set_geom(bead, bead_asset());
    let wire = b.add("point_line", "Wire", 560.0, 80.0, &[("pos", v3(0.0, 2.0, 0.0)), ("axis", ax.clone())]);
    b.con(wire, "A", bead, "frame");

    // 2 point on plane
    let puck = body(&mut b, "Puck", 190.0, 1.0, iso, (0.0, 4.0, 0.0), Some((0.0, 0.3, 0.0)));
    b.set_geom(puck, puck_asset());
    let slope = b.add("point_plane", "Slope", 560.0, 190.0, &[("pos", v3(0.0, 4.0, 0.0)), ("axis", ax)]);
    b.con(slope, "A", puck, "frame");

    // 3 Oldham coupling with a twisting moment
    let slide = body(&mut b, "Slide", 300.0, 1.0, iso, (0.0, 6.0, 0.0), Some((0.4, 0.2, 0.0)));
    b.set_geom(slide, slide_asset());
    let old = b.add("oldham", "Oldham", 560.0, 300.0, &[("pos", v3(0.0, 6.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(old, "A", slide, "frame");
    let twist = b.add(
        "force",
        "Twist",
        80.0,
        300.0,
        &[("type", ch("Moment")), ("dir", v3(0.0, 0.0, 1.0)), ("point", v3(0.0, 6.0, 0.0))],
    );
    b.con(twist, "to", slide, "frame");

    // 4 parallel axes with a tipping moment
    let panel = body(&mut b, "Panel", 410.0, 1.0, iso, (0.0, 8.0, 0.0), None);
    b.set_geom(panel, panel_asset());
    let level = b.add("parallel", "Level", 560.0, 410.0, &[("pos", v3(0.0, 8.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(level, "A", panel, "frame");
    let tip = b.add(
        "force",
        "Tip",
        80.0,
        410.0,
        &[("type", ch("Moment")), ("dir", v3(1.0, 0.0, 0.0)), ("point", v3(0.0, 8.0, 0.0))],
    );
    b.con(tip, "to", panel, "frame");

    // 5 distance along the axis (distance 0)
    let carriage = body(&mut b, "Carriage", 520.0, 1.0, iso, (0.0, 10.0, 0.5), Some((0.5, 0.0, 0.0)));
    b.set_geom(carriage, carriage_asset());
    let gap = b.add(
        "distance_z",
        "Gap",
        560.0,
        520.0,
        &[("pos", v3(0.0, 10.0, 0.5)), ("axis", v3(0.0, 0.0, 1.0)), ("distance", n(0.0))],
    );
    b.con(gap, "A", carriage, "frame");

    // 6 revolute-prismatic with a relative probe
    let rod = body(&mut b, "Rod", 630.0, 1.0, (0.0005, 1.0 / 12.0, 1.0 / 12.0), (0.5, 0.0, 0.0), None);
    b.set_geom(rod, rod_asset());
    let slot = b.add("rev_prismatic", "Slot", 560.0, 630.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(slot, "A", rod, "frame");
    let ground = b.add("ground", "Ground", 800.0, 700.0, &[]);
    let probe =
        b.add("relative_probe", "Tip distance", 800.0, 630.0, &[("pa", v3(0.5, 0.0, 0.0)), ("pb", v3(1.0, 0.0, 0.0))]);
    b.con(probe, "A", rod, "frame");
    b.con(probe, "B", ground, "frame");

    let wire_rail = b.add("body", "BeadRail", 800.0, 80.0, &[("fixed", yes())]);
    b.p.comp_mut(wire_rail).unwrap().material = Some("steel_s355".into());
    b.set_geom(wire_rail, wire_asset());
    let incline_plate = b.add("body", "Incline", 800.0, 190.0, &[("fixed", yes())]);
    b.p.comp_mut(incline_plate).unwrap().material = Some("steel_s355".into());
    b.set_geom(incline_plate, plane_asset());
    let st = b.add("body", "SlideTable", 800.0, 300.0, &[("fixed", yes())]);
    b.p.comp_mut(st).unwrap().material = Some("steel_s355".into());
    b.set_geom(st, cad_union("SlideTable", vec![("Table", block([0.4, 6.2, -0.05], [1.3, 0.9, 0.03]))]));
    let track = b.add("body", "CarriageTrack", 800.0, 520.0, &[("fixed", yes())]);
    b.p.comp_mut(track).unwrap().material = Some("steel_s355".into());
    b.set_geom(track, track_asset());
    let slot_rail = b.add("body", "SlotRail", 800.0, 560.0, &[("fixed", yes())]);
    b.p.comp_mut(slot_rail).unwrap().material = Some("steel_s355".into());
    b.set_geom(slot_rail, slot_asset());
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Newmark;
    b.p
}
