use crate::prelude::*;

/// Depth and colour cameras look at a flat wall 6 m ahead, and a wide-fan lidar looks at a 2 m box 9 m ahead (Chrono::Sensor
/// ChDepthCamera, ChCameraSensor and ChLidarSensor, after demo_SEN_camera and demo_SEN_lidar).
///
/// A Chrono depth camera reports, per pixel, the distance along the pixel ray (not the component along the optical axis).
/// For a pinhole of horizontal field of view θ and a W × H image, pixel (i, j) looks along
/// `fwd + px·right + py·up` with `px = (2(i+½)/W − 1)·tan(θ/2)` and `py = (2(j+½)/H − 1)·tan(θ/2)·H/W`.
/// * Camera looking straight at a wall at axial distance d: depth(i, j) = d·√(1 + px² + py²).
/// * Camera yawed by α about the vertical axis: the ray meets the wall plane after depth = d·√(1 + px² + py²)/(cos α + px·sin α)
///   (the set of values is the same for ±α).
///
/// The lidar sits on a second mast, 12 m to the side so that the wall is not in its way, and looks at the near face of the box
/// (9.0 m from the lidar, edges at ±1 m). A beam at azimuth θh and elevation θv meets the face plane after r = 9/(cos θv·cos θh)
/// at the lateral offset y = 9·tan θh and the height z = 9·tan θv/cos θh. The face is hit for |θh| ≤ atan(1/9) = 6.34°. A beam
/// that passes the face edge at a larger angle does not meet the box at all (the side faces lie behind the near face as
/// seen from the axis). No beam can return more than the face corner, √(81 + 1 + 1) = 9.110 m.
/// The 3.5 m mast of the cameras with its base plate; the sensor head ends just behind x = 0.3 m, where the rays start.
fn tall_mast_asset() -> GeometryAsset {
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let cyl = |a: [f64; 3], b: [f64; 3], r: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) };
    cad_union(
        "Mast",
        vec![
            ("Base plate", bx([0.0, 0.0, -3.485], [0.5, 0.5, 0.03])),
            ("Pole", cyl([0.0, 0.0, -3.48], [0.0, 0.0, 0.0], 0.055)),
            ("Pole cap", cyl([0.0, 0.0, -0.07], [0.0, 0.0, 0.02], 0.068)),
            ("Bracket arm", bx([0.1, 0.0, -0.048], [0.2, 0.06, 0.016])),
            ("Sensor housing", bx([0.225, 0.0, 0.0], [0.11, 0.16, 0.082])),
            ("Lens barrel", cyl([0.279, 0.0, 0.0], [0.296, 0.0, 0.0], 0.03)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Depth camera and wide-fan lidar ranges",
        "Mast 1 (fixed, z = 3.5 m) carries three cameras 0.3 m ahead of its axis, all looking at a flat 10 × 7 m wall whose face is 6.0 m ahead of them: a depth camera (64 × 48 pixels, 60° horizontal field of view) looking straight at the wall, a depth camera (32 × 24, 20°) yawed 20° to the side, and a colour camera (64 × 48, 60°, one light 20 m above). Mast 2 (12 m to the side) carries a lidar (81 × 5 beams over a 20° × 6° fan, 10 Hz, 100 m range) that looks at the 2 × 2 × 2 m box whose near face is 9.0 m away (no gravity, no forces). A Chrono depth camera returns the distance along each pixel ray, not the axial depth. Depth checks (px = (2(i+½)/W − 1)·tan(θ/2), py = (2(j+½)/H − 1)·tan(θ/2)·H/W, wall at axial distance d = 6 m): straight camera, depth = d·√(1 + px² + py²): nearest 6.0005 m (the pixels next to the optical axis, not the 6.0000 m of the axis itself), farthest 7.3552 m (corner pixel), mean 6.4923 m, valid pixel fraction 1; yawed camera (α = 20°), depth = d·√(1 + px² + py²)/(cos α + px·sin α): nearest 6.0985 m (the beam closest to the wall normal, still 1.6% above d), farthest 6.9607 m, mean 6.4453 m (the central ray would give d/cos α = 6.385 m), valid fraction 1. Lidar (ray / plane intersection, r = 9/(cos θv·cos θh) for |y| = 9·tan θh ≤ 1): 255 returns (the 51 beams with |θh| ≤ 6.25° of the 81, times 5 rows; the beams from ±6.5° outwards pass beside the box), nearest range 9.0000 m (the central beam), farthest 9.0662 m (the corner beam θh = 6.25°, θv = 3°; the face corner itself, 9.110 m, is the largest range any beam can give), mean range 9.0248 m, mean intensity about 0.997 (the cosine of the incidence angle), 11 scans and 11 frames in 1 s (10 Hz, the first at t = 0). The colour camera sees a lit grey wall filling the image: brightest luminance clearly above the darkest, qualitative only. Needs Chrono::Sensor with a ray tracing backend (Metal on macOS, OptiX or Vulkan elsewhere); without one the model check reports 'NO_RENDER'. The sensors see the shapes of rigid bodies only.",
    );
    // Mast 1 with the cameras, the wall in front of it
    let mast_geom = b.add_geom(tall_mast_asset());
    let mast = b.add(
        "body",
        "Mast 1",
        120.0,
        140.0,
        &[
            ("fixed", Value::Bool(true)),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(10.0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("pos", v3(0.0, 0.0, 3.5)),
        ],
    );
    b.bind_geom(mast, mast_geom);
    let wall_geom = b.add_geom(box_asset("Wall", [0.0; 3], [0.2, 10.0, 7.0], [0.0; 3]));
    let wall = b.add(
        "body",
        "Wall",
        560.0,
        140.0,
        &[
            ("fixed", Value::Bool(true)),
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(100.0)),
            ("inertia", v3(1241.0, 408.7, 833.7)),
            ("pos", v3(6.4, 0.0, 3.5)),
        ],
    );
    b.bind_geom(wall, wall_geom);
    let depth = b.add(
        "sens_camera",
        "Depth camera",
        340.0,
        50.0,
        &[
            ("rate", n(10.0)),
            ("mode", ch("Depth")),
            ("width", i(64)),
            ("height", i(48)),
            ("fov", n(60.0)),
            ("store_raw", yes()),
            ("offset", v3(0.3, 0.0, 0.0)),
        ],
    );
    let tilt = b.add(
        "sens_camera",
        "Yawed depth camera",
        340.0,
        140.0,
        &[
            ("rate", n(10.0)),
            ("mode", ch("Depth")),
            ("width", i(32)),
            ("height", i(24)),
            ("fov", n(20.0)),
            ("store_raw", yes()),
            ("offset", v3(0.3, 0.0, 0.0)),
            ("yaw", n(20.0)),
        ],
    );
    let color = b.add(
        "sens_camera",
        "Colour camera",
        340.0,
        230.0,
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
    b.con(depth, "body", mast, "frame");
    b.con(tilt, "body", mast, "frame");
    b.con(color, "body", mast, "frame");

    // Mast 2 with the lidar, the box in front of it
    let mast2 = b.add(
        "body",
        "Mast 2",
        120.0,
        400.0,
        &[
            ("fixed", Value::Bool(true)),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(10.0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("pos", v3(0.0, 12.0, 1.0)),
        ],
    );
    import_step(&mut b, mast2, "joint_sensor_mast");
    let box_geom = b.add_geom(box_asset("Target", [0.0; 3], [2.0, 2.0, 2.0], [0.0; 3]));
    let target = b.add(
        "body",
        "Target",
        560.0,
        400.0,
        &[
            ("fixed", Value::Bool(true)),
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(50.0)),
            ("inertia", v3(33.3, 33.3, 33.3)),
            ("pos", v3(10.3, 12.0, 1.0)),
        ],
    );
    b.bind_geom(target, box_geom);
    let lidar = b.add(
        "sens_lidar",
        "Wide-fan lidar",
        340.0,
        400.0,
        &[
            ("rate", n(10.0)),
            ("h_samples", i(81)),
            ("v_channels", i(5)),
            ("hfov", n(20.0)),
            ("v_max", n(3.0)),
            ("v_min", n(-3.0)),
            ("max_dist", n(100.0)),
            ("store_raw", yes()),
            ("offset", v3(0.3, 0.0, 0.0)),
            ("yaw", n(0.0)),
            ("pitch", n(0.0)),
        ],
    );
    b.con(lidar, "body", mast2, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
