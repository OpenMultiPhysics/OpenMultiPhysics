use crate::prelude::*;

/// Cart deck on four rollers carrying the IMU box and the GPS antenna.
fn cart_asset() -> GeometryAsset {
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let y_cyl = |x: f64, y: f64| GeomOp::Cylinder {
        a: pv3([x, y - 0.01, -0.03]),
        b: pv3([x, y + 0.01, -0.03]),
        radius: pnum(0.025),
    };
    let antenna = GeomOp::Cylinder { a: pv3([0.05, 0.0, 0.02]), b: pv3([0.05, 0.0, 0.045]), radius: pnum(0.038) };
    cad_union(
        "Cart",
        vec![
            ("Deck", bx([0.0, 0.0, 0.0], [0.2, 0.15, 0.05])),
            ("Front left roller", y_cyl(0.07, 0.085)),
            ("Front right roller", y_cyl(0.07, -0.085)),
            ("Rear left roller", y_cyl(-0.07, 0.085)),
            ("Rear right roller", y_cyl(-0.07, -0.085)),
            ("IMU housing", bx([-0.045, 0.0, 0.04], [0.065, 0.065, 0.035])),
            ("GPS antenna", antenna),
        ],
    )
}

/// Two rails under the rollers, the wall plate that holds the spring at x = -1 m and the legs, standing on z = 0.
fn track_asset() -> GeometryAsset {
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    cad_union(
        "Track",
        vec![
            ("Left rail", bx([-0.15, 0.085, 0.935], [1.76, 0.022, 0.02])),
            ("Right rail", bx([-0.15, -0.085, 0.935], [1.76, 0.022, 0.02])),
            ("Wall plate", bx([-1.015, 0.0, 0.99], [0.03, 0.24, 0.22])),
            ("Wall leg", bx([-1.015, 0.0, 0.45], [0.05, 0.2, 0.9])),
            ("Far cross bar", bx([0.72, 0.0, 0.915], [0.05, 0.2, 0.025])),
            ("Far leg", bx([0.72, 0.0, 0.455], [0.05, 0.05, 0.91])),
            ("Floor bar", bx([-0.15, 0.0, 0.015], [1.84, 0.24, 0.03])),
        ],
    )
}

/// Spring-mass oscillator measured by an IMU and a GPS receiver (Chrono::Sensor, after demo_SEN_GPSIMU).
///
/// Cart of mass m = 2 kg on a horizontal guide (x), linear spring k = 50 N/m with rest length 1 m from a wall point at
/// x = -1 m, released at x0 = 0.5 m from rest (equilibrium x = 0). Then x(t) = x0 cos(w t), w = sqrt(k/m) = 5 rad/s,
/// T = 2 pi / w = 1.257 s, and
/// * accelerometer: a_x = -w^2 x(t) (peak 12.5 m/s^2), a_y = 0, a_z = +g = 9.81 m/s^2 (specific force: the guide supports
///   the weight), gyroscope: 0;
/// * GPS: east offset = x(t), north = 0, up = 1 m (the cart height), longitude = lon0 + x / (R cos(lat)) with R = 6 371 km.
pub fn build() -> Project {
    let mut b = B::new(
        "Spring-mass oscillator read by an IMU and a GPS receiver",
        "A 2 kg cart on a horizontal guide with a 50 N/m spring is released 0.5 m from equilibrium: x(t) = 0.5 cos(5 t), period 1.257 s. The IMU on the cart reads the specific force: a_x = -25 x(t) (peak 12.5 m/s^2), a_z = +g = 9.81 m/s^2 (the guide carries the weight), gyroscope zero. The GPS receiver reads the east offset x(t) (reference latitude 43.07 deg, longitude -89.4 deg: longitude = lon0 + x/(R cos lat) with R = 6371 km), north zero and up 1 m (the cart height). Both sensors hold their readings between samples (100 Hz and 20 Hz). Needs Chrono built with Chrono::Sensor; the readings are result channels and control-signal outputs. The cart carries the IMU box and the antenna and rolls on two fixed rails.",
    );
    let gnd = b.add("ground", "Wall", 80.0, 260.0, &[]);
    let geom = b.add_geom(cart_asset());
    let cart = b.add(
        "body",
        "Cart",
        420.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.01, 0.01, 0.01)),
            ("pos", v3(0.5, 0.0, 1.0)),
        ],
    );
    b.bind_geom(cart, geom);
    let guide =
        b.add("prismatic", "Guide", 250.0, 200.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(1.0, 0.0, 0.0))]);
    let spring = b.add(
        "tsda",
        "Spring",
        250.0,
        300.0,
        &[("pa", v3(-1.0, 0.0, 1.0)), ("pb", v3(0.5, 0.0, 1.0)), ("k", n(50.0)), ("c", n(0.0)), ("l0", n(1.0))],
    );
    let imu = b.add("sens_imu", "IMU", 640.0, 100.0, &[("rate", n(100.0))]);
    let gps = b.add(
        "sens_gps",
        "GPS",
        640.0,
        260.0,
        &[("rate", n(20.0)), ("lat0", n(43.07)), ("lon0", n(-89.4)), ("alt0", n(260.0))],
    );
    b.con(guide, "A", cart, "frame");
    b.con(guide, "B", gnd, "frame");
    b.con(spring, "A", gnd, "frame");
    b.con(spring, "B", cart, "frame");
    b.con(imu, "body", cart, "frame");
    b.con(gps, "body", cart, "frame");
    let track = b.add("body", "Track", 80.0, 400.0, &[("fixed", yes())]);
    b.p.comp_mut(track).unwrap().material = Some("steel_s355".into());
    b.set_geom(track, track_asset());
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
