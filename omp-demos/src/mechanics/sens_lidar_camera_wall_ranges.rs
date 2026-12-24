use crate::prelude::*;

/// A lidar and a colour camera on a fixed mast look at the flat face of a stationary 2 m box 9 m ahead
/// (Chrono::Sensor ChLidarSensor and ChCameraSensor, after demo_SEN_lidar and demo_SEN_camera).
///
/// The sensors sit 0.3 m ahead of the mast axis and look along +x. The near face of the box (centre at x = 10.3 m,
/// 2 m edge) is the plane x = 9.3 m, 9.0 m from the sensors. A lidar ray at horizontal angle θh and vertical angle θv
/// meets the plane after r = 9 / (cos θv · cos θh):
/// * nearest return 9.000 m (the central ray, θh = θv = 0);
/// * farthest return 9 / (cos 5° · cos 3°) = 9.0468 m (the corner of the 10° × 6° fan);
/// * mean return 9.0182 m, the mean of 9 / (cos θv · cos θh) over the 41 × 5 grid (the end angles are included);
/// * 41 · 5 = 205 returns per scan, 11 scans in 1 s (10 Hz, the first at t = 0).
pub fn build() -> Project {
    let mut b = B::new(
        "Lidar and camera looking at a wall",
        "A lidar (41 × 5 rays over a 10° × 6° fan, 10 Hz, 100 m range) and a colour camera (64 × 48 pixels, 60° field of view, one light source 20 m above) are mounted 0.3 m ahead of a fixed mast and look along +x at the flat 2 × 2 m face of a stationary 2 m box whose near face is 9.0 m from the sensors (no gravity, no forces). The fan lies entirely within the face (±0.8 m horizontally, ±0.5 m vertically at 9 m, the face spans ±1 m). Check (ray / plane intersection): a ray at the horizontal and vertical angles θh and θv meets the face at r = 9.0 m / (cos θv·cos θh). The scan summaries are therefore: 205 returns (41 × 5), nearest range 9.000 m (the central ray), farthest range 9.0468 m (the corner ray, θh = 5°, θv = 3°), mean range 9.0182 m (the mean of the formula over the 41 × 5 angle grid including the end angles) and 11 scans in 1 s; the mean intensity is the reflectivity of the face seen head-on (0.998). The camera produces 11 frames; its brightest luminance and mean colour channels (a lit grey face on a dark background) are qualitative. Needs Chrono::Sensor with a ray tracing backend (Metal on macOS, OptiX or Vulkan elsewhere); without one the model check reports 'NO_RENDER'. The sensors see the shapes of rigid bodies only.",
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
    let wall_geom = b.add_geom(box_asset("Target", [0.0; 3], [2.0, 2.0, 2.0], [0.0; 3]));
    let target = b.add(
        "body",
        "Target",
        560.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(50.0)),
            ("inertia", v3(33.3, 33.3, 33.3)),
            ("pos", v3(10.3, 0.0, 1.0)),
            ("vel", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.bind_geom(target, wall_geom);
    let lidar = b.add(
        "sens_lidar",
        "Lidar",
        340.0,
        60.0,
        &[
            ("rate", n(10.0)),
            ("h_samples", i(41)),
            ("v_channels", i(5)),
            ("hfov", n(10.0)),
            ("v_max", n(3.0)),
            ("v_min", n(-3.0)),
            ("max_dist", n(100.0)),
            ("store_raw", yes()),
            ("offset", v3(0.3, 0.0, 0.0)),
            ("yaw", n(0.0)),
            ("pitch", n(0.0)),
        ],
    );
    let cam = b.add(
        "sens_camera",
        "ColorCam",
        340.0,
        220.0,
        &[
            ("rate", n(10.0)),
            ("mode", ch("Color (RGBA)")),
            ("width", i(64)),
            ("height", i(48)),
            ("fov", n(60.0)),
            ("store_raw", yes()),
            ("offset", v3(0.3, 0.0, 0.0)),
            ("light", v3(0.0, 0.0, 20.0)),
        ],
    );
    b.con(lidar, "body", mast, "frame");
    b.con(cam, "body", mast, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
