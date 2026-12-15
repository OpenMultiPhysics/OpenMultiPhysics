#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Position control from a GPS receiver (Chrono::Sensor): the east offset of the receiver sets the force of a Linear Actuator.
///
/// Cart m = 2 kg on a guide along x (no gravity), damper c = 8 N·s/m to the ground, force F = K·(r - east) = 8·(0.4 - x) from a
/// Signal Sum (s1 = -8, bias = 8·0.4 = 3.2 N). Closed loop m·x'' + c·x' + K·x = K·r:
///   omega_n = sqrt(K/m) = 2 rad/s, zeta = c/(2·sqrt(K·m)) = 1 (critical damping),
///   x(t) = r·(1 - (1 + omega_n·t)·exp(-omega_n·t)),  r = 0.4 m  (x = 0.2 m at t = 0.839 s, 0.3998 m at t = 5 s, no overshoot).
/// The GPS holds each reading for 20 ms (50 Hz) and the loop adds one 1 ms step, an extra delay of about 11 ms that moves the
/// trajectory by under 1 % of r. The fix reads latitude 43.07 deg, longitude = lon0 + east/(R·cos lat) with R = 6371 km, altitude 261 m.
pub fn build() -> Project {
    let mut b = B::new(
        "GPS position hold - the east offset of a GPS receiver sets a force",
        "A 2 kg cart on a horizontal guide (no gravity, damper 8 N·s/m to the ground) is pushed by a Linear Actuator in force control. A GPS receiver on the cart (50 Hz, reference 43.07° N, 89.4° W, 260 m) delivers the east offset; a Signal Sum forms F = 8·(0.4 - east) and a Signal Actuator writes it to the actuator, so the cart is held 0.4 m east of its start by feedback from the receiver. The other five GPS outputs (latitude, longitude, altitude, north, up) end in monitor gains. Analytic check: m·x'' + c·x' + K·x = K·r with K = 8 N/m, so ω_n = 2 rad/s, ζ = 1 and x(t) = 0.4·(1 - (1 + 2t)·exp(-2t)) m: 0.2 m after 0.839 s, 0.3998 m after 5 s, no overshoot (the 50 Hz sample and hold adds about 11 ms of delay, under 1 % of r). The GPS channels give north 0, up 1 m, altitude 261 m and longitude lon0 + east/(R·cos lat). Needs Chrono built with Chrono::Sensor.",
    );
    let ground = b.add("ground", "Frame", 60.0, 300.0, &[]);
    let cart = b.add("body", "Cart", 420.0, 300.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(2.0)), ("inertia", v3(0.01, 0.01, 0.01)), ("pos", v3(0.0, 0.0, 1.0))]);
    b.set_geom(cart, box_asset("Cart", [0.0; 3], [0.2, 0.2, 0.1], [0.0; 3]));
    let drive = b.add("motor_lin", "Drive", 240.0, 300.0, &[("mode", ch("Force")), ("pos", v3(0.0, 0.0, 1.0)), ("axis", v3(1.0, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    let damper = b.add("tsda", "Damper", 240.0, 440.0, &[("pt_mode", ch("Absolute")), ("pa", v3(0.0, 0.0, 1.0)), ("pb", v3(-0.5, 0.0, 1.0)), ("k", n(0.0)), ("c", n(8.0)), ("l0", n(0.5))]);
    let gps = b.add("sens_gps", "GPS", 420.0, 120.0, &[("rate", n(50.0)), ("lat0", n(43.07)), ("lon0", n(-89.4)), ("alt0", n(260.0))]);
    let sum = b.add("ctl_sum", "Error", 640.0, 60.0, &[("s1", n(-8.0)), ("s2", n(0.0)), ("s3", n(0.0)), ("bias", n(8.0 * 0.4))]);
    let act = b.add("ctl_actuator", "ForceCmd", 820.0, 60.0, &[("target", txt("Drive | fn")), ("scale", n(1.0)), ("offset", n(0.0)), ("u_min", n(-20.0)), ("u_max", n(20.0))]);
    b.con(drive, "slider", cart, "frame");
    b.con(drive, "guide", ground, "frame");
    b.con(damper, "A", cart, "frame");
    b.con(damper, "B", ground, "frame");
    b.con(gps, "body", cart, "frame");
    b.con(gps, "east", sum, "in1");
    b.con(sum, "out", act, "in");
    for (k, (iface, name)) in [("lat", "LatMon"), ("lon", "LonMon"), ("alt", "AltMon"), ("north", "NorthMon"), ("up", "UpMon")].into_iter().enumerate() {
        let mon = b.add("ctl_gain", name, 640.0, 180.0 + 60.0 * k as f32, &[("gain", n(1.0)), ("bias", n(0.0))]);
        b.con(gps, iface, mon, "in");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
