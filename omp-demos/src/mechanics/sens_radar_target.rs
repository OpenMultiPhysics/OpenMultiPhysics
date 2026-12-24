use crate::prelude::*;

/// A radar on a fixed mast sees a 2 m box that moves away at 2 m/s (Chrono::Sensor ChRadarSensor, after demo_SEN_radar).
///
/// Radar at x = 0.3 m (mounting offset on the mast at the origin), view direction +x, 60 deg x 20 deg field of view with
/// 64 x 16 beams, range 100 m. The box (2 x 2 x 2 m, centre at x = 20.3 m, speed 2 m/s along +x, no gravity) has its near
/// face 19.3 m from the origin, i.e. 19.0 m from the radar at t = 0. Expected scan summaries:
/// * nearest range = 19.0 m + 2 m/s · t (the central beams hit the near face almost head on);
/// * mean relative speed = 2 m/s (the Doppler velocity of the box relative to the stationary radar, magnitude);
/// * detections > 0 whenever the box is in the field of view: about 30 beams (the box subtends +-3 deg at 19 m, beam
///   spacing 0.94 deg x 1.25 deg), falling slowly as the box recedes; farthest range = nearest range + a few cm.
pub fn build() -> Project {
    let mut b = B::new(
        "Radar tracking a receding box",
        "A radar (64 × 16 beams, 60° × 20° field of view, 100 m range, 10 Hz scan rate) on a fixed mast looks along +x at a 2 × 2 × 2 m box that starts 20.3 m ahead of the mast and moves away at 2 m/s (no gravity, no forces). The radar sits 0.3 m ahead of the mast axis, so the near face of the box is 19.0 m from it at t = 0. Expected result channels of the last scan: nearest range = 19.0 m + 2 m/s · t (25.0 m at 3 s; the beams through the middle of the face hit it head on), mean range a few centimetres above it (oblique beams near the box edges travel slightly farther), mean relative speed = 2 m/s (magnitude of the Doppler velocity of the box relative to the stationary radar), and about 30 detections at 19 m (the box spans ±3° of view, the beams are spaced 0.94° × 1.25°), decreasing slowly as the box recedes; 'scans' counts the 10 Hz scans (30 at 3 s). Needs Chrono::Sensor with a ray tracing backend (Metal on macOS, OptiX or Vulkan elsewhere). The radar sees the shapes of rigid bodies only.",
    );
    let mast = b.add(
        "body",
        "Mast",
        120.0,
        140.0,
        &[
            ("fixed", Value::Bool(true)),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(10.0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("pos", v3(0.0, 0.0, 1.0)),
        ],
    );
    import_step(&mut b, mast, "joint_sensor_mast");
    let box_geom = b.add_geom(box_asset("Target", [0.0; 3], [2.0, 2.0, 2.0], [0.0; 3]));
    let target = b.add(
        "body",
        "Target",
        560.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(50.0)),
            ("inertia", v3(33.3, 33.3, 33.3)),
            ("pos", v3(20.3, 0.0, 1.0)),
            ("vel", v3(2.0, 0.0, 0.0)),
        ],
    );
    b.bind_geom(target, box_geom);
    let radar = b.add(
        "sens_radar",
        "Radar",
        340.0,
        140.0,
        &[("rate", n(10.0)), ("offset", v3(0.3, 0.0, 0.0)), ("max_dist", n(100.0))],
    );
    b.con(radar, "body", mast, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 3.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
