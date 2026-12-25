use crate::prelude::*;

fn block(c: [f64; 3], size: [f64; 3]) -> GeomOp {
    GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) }
}

fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Box turned 30 deg down about y, at distance `s` along the track from its start and `h` normal to it, in the frame
/// of the wedge body (the track starts at (-0.6, 0, 0.3) there).
fn sloped(s: f64, h: f64, size: [f64; 3]) -> GeomOp {
    let (sn, cs) = 30f64.to_radians().sin_cos();
    GeomOp::Box {
        center: pv3([-0.6 + s * cs + h * sn, 0.0, 0.3 - s * sn + h * cs]),
        size: pv3(size),
        rot_deg: pv3([0.0, 30.0, 0.0]),
    }
}

/// Wedge-shaped sled with the straight 30 degree track wire above its inclined face.
fn wedge_asset() -> GeometryAsset {
    let (sn, cs) = 30f64.to_radians().sin_cos();
    let on_track = |s: f64| [-0.6 + s * cs, 0.0, 0.3 - s * sn];
    cad_csg(
        "Wedge",
        vec![
            ("Block", BoolOpOrMod::Union, block([1.13, 0.0, -0.8], [3.46, 0.16, 2.0])),
            // everything above the face 0.12 m below the track
            ("Face", BoolOpOrMod::Subtract, sloped(2.0, 0.88, [6.0, 0.3, 2.0])),
            ("Window", BoolOpOrMod::Subtract, block([0.15, 0.0, -1.15], [1.1, 0.3, 0.9])),
            ("Track wire", BoolOpOrMod::Union, rod(on_track(-0.06), on_track(4.0), 0.015)),
            ("Upper pin", BoolOpOrMod::Union, sloped(-0.04, -0.07, [0.035, 0.05, 0.14])),
            ("Lower pin", BoolOpOrMod::Union, sloped(3.85, -0.07, [0.035, 0.05, 0.14])),
        ],
    )
}

/// Carrier deck with the straight track wire 0.3 m above its centre on two end posts.
fn carrier_asset() -> GeometryAsset {
    cad_union(
        "Carrier",
        vec![
            ("Deck", block([0.0; 3], [1.28, 0.2, 0.1])),
            ("Left post", block([-0.6, 0.0, 0.18], [0.04, 0.05, 0.28])),
            ("Right post", block([0.6, 0.0, 0.18], [0.04, 0.05, 0.28])),
            ("Track wire", rod([-0.62, 0.0, 0.3], [0.62, 0.0, 0.3], 0.012)),
        ],
    )
}

/// Two guide beds under the sleds: one for the wedge at z = -2.1 m, one for the carrier at z = -0.35 m.
fn bed_asset() -> GeometryAsset {
    cad_union(
        "Beds",
        vec![
            ("Wedge bed", block([1.3, 0.0, -2.135], [4.8, 0.26, 0.07])),
            ("Carrier bed", block([0.35, 3.0, -0.375], [2.0, 0.14, 0.05])),
            ("Carrier bed pier 1", block([-0.45, 3.0, -1.27], [0.08, 0.1, 1.8])),
            ("Carrier bed pier 2", block([1.15, 3.0, -1.27], [0.08, 0.1, 1.8])),
            ("Floor slab", block([1.3, 1.5, -2.185], [4.8, 3.4, 0.04])),
        ],
    )
}

/// Two carriers on frictionless horizontal guides, each carrying a curve (a spline fixed to the carrier) that a follower
/// point is held on: a bead sliding down a straight 30 degree track (Point on Spline), and a follower driven along a
/// straight track by a time law (Trajectory joint).
pub fn build() -> Project {
    let phi = 30.0f64.to_radians();
    let (m_bead, m_wedge, m_follow, m_car) = (1.0, 3.0, 1.0, 3.0);
    let mut b = B::new(
        "Spline guides on moving carriers: bead on a wedge and a driven follower",
        "Both the curve and the follower are bodies, so the joint reaction moves the carrier. (1) Bead on a wedge: a 1 kg bead is held by a Point on Spline joint on a straight track (four 1 m segments, 30 degrees below the horizontal) fixed to a 3 kg wedge that slides on a frictionless horizontal guide; gravity acts, the bead is released at rest. The classic wedge problem gives the wedge acceleration A = m g sin(phi) cos(phi) / (M + m sin^2(phi)) = 1.307 m/s2 (opposite to the bead's horizontal motion), the bead's acceleration along the track a = (M + m) g sin(phi) / (M + m sin^2(phi)) = 6.037 m/s2 relative to the wedge, and the contact force N = M m g cos(phi) / (M + m sin^2(phi)) = 7.84 N, perpendicular to the track and equal to M A horizontally; the wedge is at x = A t^2 / 2 = 0.654 m and the bead 3.02 m down the track after 1 s, and the horizontal momentum m v_bead + M v_wedge stays zero. \
         (2) Driven follower: a 1 kg follower is moved along a straight 1 m track fixed to a 3 kg carrier by the Trajectory joint with the time law s(t) = (1 - cos(pi t)) / 2, from the start (s = 0) to the end (s = 1) of the curve in 1 s. The carrier recoils so that the horizontal momentum stays zero, m_carrier v_carrier + m_follower v_follower = 0, the follower ends 1 m ahead of where it started relative to the carrier (x_rel from -0.5 m to +0.5 m, symmetric about the middle of the run), and the joint force on the carrier is -m_follower a_follower. The spline parameter s is not proportional to the distance along the curve between the points, but the curve is symmetric, so the middle of the time law is the middle of the track. The wedge is drawn as a triangular sled with the track wire above its face; the mass properties are the ones given.",
    );
    // wedge and bead on a straight track along (cos 30, 0, -sin 30)
    let wedge = b.add(
        "body",
        "Wedge",
        420.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_wedge)),
            ("inertia", v3(0.15, 0.15, 0.15)),
            ("pos", v3(0.6, 0.0, -0.3)),
        ],
    );
    b.set_geom(wedge, wedge_asset());
    let bead = b.add(
        "body",
        "Bead",
        100.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m_bead)),
            ("inertia", v3(0.05, 0.05, 0.05)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(bead, sphere_asset("Bead", [0.0; 3], 0.08));
    let pts: Vec<String> =
        (0..5).map(|k| format!("{:.6} 0 {:.6}", k as f64 * phi.cos(), -(k as f64) * phi.sin())).collect();
    let track = b.add(
        "point_spline",
        "Track",
        260.0,
        80.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("points", Value::Text(pts.join("; ")))],
    );
    b.con(track, "A (follower)", bead, "frame");
    b.con(track, "B (curve)", wedge, "frame");
    let g1 = b.add("prismatic", "WedgeGuide", 580.0, 80.0, &[("pos", v3(0.6, 0.0, -0.3)), ("axis", v3(1.0, 0.0, 0.0))]);
    b.con(g1, "A", wedge, "frame");
    // follower on a straight track fixed to a carrier, driven by s(t)
    let y = 3.0;
    let car = b.add(
        "body",
        "Carrier",
        420.0,
        300.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_car)),
            ("inertia", v3(0.15, 0.15, 0.15)),
            ("pos", v3(0.5, y, -0.3)),
        ],
    );
    b.set_geom(car, carrier_asset());
    let fol = b.add(
        "body",
        "Follower",
        100.0,
        300.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m_follow)),
            ("inertia", v3(0.05, 0.05, 0.05)),
            ("pos", v3(0.0, y, 0.0)),
        ],
    );
    b.set_geom(fol, sphere_asset("Follower", [0.0; 3], 0.08));
    let pts: Vec<String> = (0..5).map(|k| format!("{:.4} {:.4} 0", 0.25 * k as f64, y)).collect();
    let path = b.add(
        "trajectory",
        "Path",
        260.0,
        300.0,
        &[
            ("pa", v3(0.0, y, 0.0)),
            ("points", Value::Text(pts.join("; "))),
            ("fn", f(FnSpec::Sine { amp: 0.5, freq: 0.5, phase: -std::f64::consts::FRAC_PI_2, offset: 0.5 })),
        ],
    );
    b.con(path, "A (follower)", fol, "frame");
    b.con(path, "B (curve)", car, "frame");
    let g2 =
        b.add("prismatic", "CarrierGuide", 580.0, 300.0, &[("pos", v3(0.5, y, -0.3)), ("axis", v3(1.0, 0.0, 0.0))]);
    b.con(g2, "A", car, "frame");
    let beds = b.add("body", "Beds", 580.0, 190.0, &[("fixed", yes())]);
    b.p.comp_mut(beds).unwrap().material = Some("steel_s355".into());
    b.set_geom(beds, bed_asset());
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
