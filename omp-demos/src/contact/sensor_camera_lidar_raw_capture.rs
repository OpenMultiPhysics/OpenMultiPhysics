//! Compact 3D perception scene capturing raw RGBA camera frames, depth maps, and LiDAR XYZI
//! point clouds (`store_raw = true`) of a rigid wall and bouncing target box.
use crate::prelude::*;

// Fixed sensor mast at x = 0, z = 1.5 m carrying ColorCam, DepthCam, and Lidar at offset -0.2 m
// along -X (sensor origin at (-0.20, 0.0, 1.50) m looking along -X, yaw = 180 deg, so the default
// +X/+Y/+Z isometric camera has a completely unobstructed view of Mast, TargetBox, and Wall):
//   - Floor: top surface at z = 0.0 m extending under Mast and Wall, restitution e = 0.85
//   - Wall: fixed 0.2 x 6.0 x 4.0 m slab at x = -6.30 m -> near face at x = -6.20 m (d_wall = 6.00 m)
//   - TargetBox: 0.8 m cube (m = 2.0 kg, e = 0.85) dropped from (-3.60, 0.0, 1.80) m -> near face
//     at x = -3.20 m (d_box = 3.00 m), initial bottom clearance h0 = 1.40 m above Floor.
const Z_MAST: f64 = 1.50;
const X_SENS_OFF: f64 = 0.20;
const D_BOX: f64 = 3.00;
const D_WALL: f64 = 6.00;
const BOX_L: f64 = 0.80;
const Z_BOX0: f64 = 1.80;
const E_REST: f64 = 0.85;
const G: f64 = 9.81;

/// Mast drawn about the sensor height: foot plate on the floor, tube, and a sensor head with the camera housing and
/// the LiDAR drum. The head ends 15 mm behind the sensor origin (x = -0.2 m), so nothing sits in the fields of view.
fn mast_asset() -> GeometryAsset {
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let cyl = |x: f64, z0: f64, z1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([x, 0.0, z0]),
        b: pv3([x, 0.0, z1]),
        radius: pnum(r),
    };
    let flange = GeomOp::Cone { a: pv3([0.0, 0.0, -1.48]), b: pv3([0.0, 0.0, -1.38]), ra: pnum(0.11), rb: pnum(0.055) };
    cad_union(
        "Mast",
        vec![
            ("Foot plate", bx([0.0, 0.0, -1.49], [0.40, 0.40, 0.02])),
            ("Foot flange", flange),
            ("Tube", cyl(0.0, -1.48, 0.12, 0.055)),
            ("Tube cap", cyl(0.0, 0.11, 0.14, 0.065)),
            ("Sensor bracket", bx([-0.11, 0.0, -0.046], [0.15, 0.12, 0.012])),
            ("Camera housing", bx([-0.1475, 0.0, -0.006], [0.075, 0.11, 0.07])),
            ("LiDAR drum", cyl(-0.14, 0.028, 0.09, 0.045)),
        ],
    )
}

/// Raw perception capture: Color RGBA camera, Depth camera, and 3D LiDAR (`store_raw = true`).
///
/// Analytic reference:
/// - All three ray-traced sensors (`ColorCam`, `DepthCam`, `Lidar`) run at `10 Hz` over `1.2 s`
///   with `store_raw = true`, recording `13` raw RGBA8 frames (`64 x 48`), `13` raw float32 depth
///   maps (`64 x 48`), and `13` raw XYZI LiDAR point clouds (`61 x 9 = 549` rays over `50 deg x
///   24 deg` FoV) into `CaseResult::sensor_raw` for the Results `Sensors` tab, 3D LiDAR overlay,
///   and Camera PiP.
/// - Bouncing target kinematics (`h0 = 1.40 m`, `e = 0.85`, `g = 9.81 m/s^2`): `TargetBox` hits
///   `Floor` at `t_hit = sqrt(2*h0/g) = 0.534 s` and rebounds to peak CoM height `z_peak = 0.40 +
///   e^2 * 1.40 = 1.412 m` at `t_peak = (1 + e) * t_hit = 0.988 s`.
/// - Geometric range checks (sensor origin at `x = 0.20 m, z = 1.50 m`):
///   - At `t = 0.0 s` (`TargetBox` spans `z in [1.40, 2.20] m`, crossing the optical axis), the
///     central ray hits the box near face at exact distance `d_box = 3.000 m` (`Lidar | nearest
///     range = 3.000 m`, `DepthCam | nearest depth ≈ 3.000 m`).
///   - Outer rays bypass the box (`|y| > 0.40 m`) and hit the background `Wall` at axial distance
///     `d_wall = 6.000 m`: LiDAR corner beam (`theta_h = 25 deg`, `theta_v = 12 deg`) returns
///     `6.0 / (cos 25 deg * cos 12 deg) = 6.768 m` with all `549` beams returning valid hits.
///   - Needs Chrono::Sensor with a ray-tracing backend (Metal, OptiX, or Vulkan).
pub fn build() -> Project {
    let h0 = Z_BOX0 - 0.5 * BOX_L;
    let t_hit = (2.0 * h0 / G).sqrt();
    let z_peak = 0.5 * BOX_L + E_REST * E_REST * h0;
    let t_peak = (1.0 + E_REST) * t_hit;
    let r_lidar_corner = D_WALL / (25.0_f64.to_radians().cos() * 12.0_f64.to_radians().cos());

    let desc = format!(
        "A compact 3D perception scene mounted on a fixed Mast (z = {Z_MAST:.2} m, sensor offset \
         -{X_SENS_OFF:.2} m along -X, looking along -X so the default isometric view is completely \
         unobstructed) carries three ray-traced Chrono::Sensor components all with \
         store_raw = true at 10 Hz over 1.2 s: a 64 x 48 Color (RGBA) camera (ColorCam, 60 deg \
         FoV), a 64 x 48 Depth camera (DepthCam, 60 deg FoV), and a 61 x 9 spinning 3D LiDAR \
         (Lidar, 50 deg x 24 deg fan, 30 m max range). The sensors observe a fixed background Wall \
         whose near face sits {D_WALL:.2} m ahead (x = -6.20 m) and a {BOX_L:.1} m bouncing \
         TargetBox (m = 2.0 kg, e = {E_REST:.2}) dropped from z = {Z_BOX0:.2} m at axial distance \
         {D_BOX:.2} m (near face x = -3.20 m) onto a contact Floor (z = 0, e = {E_REST:.2}, NSC + \
         APGD complementarity contact). Every sensor retains \
         13 raw frames/point clouds in CaseResult::sensor_raw so the Results Sensors tab, 3D LiDAR \
         point-cloud overlay, and Camera PiP populate directly. Analytic check: TargetBox hits \
         Floor at t = {t_hit:.3} s and rebounds to peak CoM height z = {z_peak:.3} m at t = \
         {t_peak:.3} s; at t = 0 s the central ray hits TargetBox at exact nearest range \
         {D_BOX:.3} m (Lidar | nearest range = 3.000 m, DepthCam | nearest depth ≈ 3.000 m), \
         while outer LiDAR beams hit the 6.00 m Wall out to corner range {r_lidar_corner:.3} m \
         with 549 returns per scan. Needs Chrono::Sensor with a ray-tracing backend (Metal, OptiX \
         or Vulkan). Plot TargetBox | position z, Lidar | nearest range / mean range and DepthCam \
         | nearest depth / mean depth."
    );

    let mut b = B::new("Perception mast - raw Color, Depth camera and LiDAR capture", &desc);
    b.note(
        60.0,
        20.0,
        "Fixed Mast carries ColorCam (RGBA), DepthCam (Depth) and Lidar — all with store_raw = true — observing Wall (6 m) and bouncing TargetBox (3 m).",
    );

    let mast = b.add(
        "body",
        "Mast",
        100.0,
        200.0,
        &[
            ("fixed", yes()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(20.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1.0, 1.0, 0.2)),
            ("pos", v3(0.0, 0.0, Z_MAST)),
        ],
    );
    b.set_geom(mast, mast_asset());
    b.p.comp_mut(mast).unwrap().material = Some("steel_s355".into());

    let color_cam = b.add(
        "sens_camera",
        "ColorCam",
        340.0,
        80.0,
        &[
            ("rate", n(10.0)),
            ("mode", ch("Color (RGBA)")),
            ("width", i(64)),
            ("height", i(48)),
            ("fov", n(60.0)),
            ("light", v3(-2.0, -3.0, 8.0)),
            ("store_raw", yes()),
            ("offset", v3(-X_SENS_OFF, 0.0, 0.0)),
            ("yaw", n(180.0)),
            ("pitch", n(0.0)),
        ],
    );
    let depth_cam = b.add(
        "sens_camera",
        "DepthCam",
        340.0,
        200.0,
        &[
            ("rate", n(10.0)),
            ("mode", ch("Depth")),
            ("width", i(64)),
            ("height", i(48)),
            ("fov", n(60.0)),
            ("store_raw", yes()),
            ("offset", v3(-X_SENS_OFF, 0.0, 0.0)),
            ("yaw", n(180.0)),
            ("pitch", n(0.0)),
        ],
    );
    let lidar = b.add(
        "sens_lidar",
        "Lidar",
        340.0,
        320.0,
        &[
            ("rate", n(10.0)),
            ("h_samples", i(61)),
            ("v_channels", i(9)),
            ("hfov", n(50.0)),
            ("v_max", n(12.0)),
            ("v_min", n(-12.0)),
            ("max_dist", n(30.0)),
            ("store_raw", yes()),
            ("offset", v3(-X_SENS_OFF, 0.0, 0.0)),
            ("yaw", n(180.0)),
            ("pitch", n(0.0)),
        ],
    );
    b.con(color_cam, "body", mast, "frame");
    b.con(depth_cam, "body", mast, "frame");
    b.con(lidar, "body", mast, "frame");

    // Rigid contact floor extending cleanly beneath both Mast (x = 0) and Wall (x = -6.30 m)
    let floor = b.add(
        "floor",
        "Floor",
        600.0,
        320.0,
        &[("friction", n(0.4)), ("restitution", n(E_REST))],
    );
    b.set_geom(floor, box_asset("Floor", [-3.2, 0.0, -0.05], [8.6, 6.8, 0.10], [0.0; 3]));

    // Bouncing rigid target box whose near face is exactly D_BOX = 3.00 m ahead of the sensors (-X)
    let target = b.add(
        "body",
        "TargetBox",
        600.0,
        140.0,
        &[
            ("mass", n(2.0)),
            ("pos", v3(-(X_SENS_OFF + D_BOX + 0.5 * BOX_L), 0.0, Z_BOX0)),
            ("collide", yes()),
            ("friction", n(0.4)),
            ("restitution", n(E_REST)),
        ],
    );
    b.set_geom(target, box_asset("TargetBox", [0.0; 3], [BOX_L; 3], [0.0; 3]));
    b.p.comp_mut(target).unwrap().material = Some("brass_c360".into());

    // Fixed background wall on the -X side (near face at x = -6.20 m, D_WALL = 6.00 m) for unobstructed isometric view
    let wall = b.add(
        "body",
        "Wall",
        840.0,
        200.0,
        &[
            ("fixed", yes()),
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(100.0)),
            ("inertia", v3(100.0, 100.0, 100.0)),
            ("pos", v3(-(X_SENS_OFF + D_WALL + 0.10), 0.0, 2.0)),
        ],
    );
    b.set_geom(wall, box_asset("Wall", [0.0; 3], [0.20, 6.0, 4.0], [0.0; 3]));
    b.p.comp_mut(wall).unwrap().material = Some("al_6061_t6".into());

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.solver = Some(LinearSolver::Apgd);
    s.t_end = 1.2;
    s.dt = 1e-3;
    s.out_dt = 0.02;
    s.gravity = [0.0, 0.0, -G];
    b.p
}
