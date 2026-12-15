#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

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
        "A 2 kg cart on a horizontal guide with a 50 N/m spring is released 0.5 m from equilibrium: x(t) = 0.5 cos(5 t), period 1.257 s. The IMU on the cart reads the specific force: a_x = -25 x(t) (peak 12.5 m/s^2), a_z = +g = 9.81 m/s^2 (the guide carries the weight), gyroscope zero. The GPS receiver reads the east offset x(t) (reference latitude 43.07 deg, longitude -89.4 deg: longitude = lon0 + x/(R cos lat) with R = 6371 km), north zero and up 1 m (the cart height). Both sensors hold their readings between samples (100 Hz and 20 Hz). Needs Chrono built with Chrono::Sensor; the readings are result channels and control-signal outputs.",
    );
    let gnd = b.add("ground", "Wall", 80.0, 260.0, &[]);
    let geom = b.add_geom(box_asset("Cart", [0.0; 3], [0.2, 0.2, 0.1], [0.0; 3]));
    let cart = b.add("body", "Cart", 420.0, 140.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(2.0)), ("inertia", v3(0.01, 0.01, 0.01)), ("pos", v3(0.5, 0.0, 1.0))]);
    b.bind_geom(cart, geom);
    let guide = b.add("prismatic", "Guide", 250.0, 200.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    let spring = b.add("tsda", "Spring", 250.0, 300.0, &[("pa", v3(-1.0, 0.0, 1.0)), ("pb", v3(0.5, 0.0, 1.0)), ("k", n(50.0)), ("c", n(0.0)), ("l0", n(1.0))]);
    let imu = b.add("sens_imu", "IMU", 640.0, 100.0, &[("rate", n(100.0))]);
    let gps = b.add("sens_gps", "GPS", 640.0, 260.0, &[("rate", n(20.0)), ("lat0", n(43.07)), ("lon0", n(-89.4)), ("alt0", n(260.0))]);
    b.con(guide, "A", cart, "frame");
    b.con(guide, "B", gnd, "frame");
    b.con(spring, "A", gnd, "frame");
    b.con(spring, "B", cart, "frame");
    b.con(imu, "body", cart, "frame");
    b.con(gps, "body", cart, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
