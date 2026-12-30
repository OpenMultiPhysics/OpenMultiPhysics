//! Turnkey 3-DOF articulated RRR robot arm imported directly from an embedded URDF XML string.
use crate::prelude::*;
use omp_core::robotics::import_robot::{RobotControllerKind, RobotFormat, RobotImportOptions, import_robot_from_str};
use std::f64::consts::PI;

// Kinematic link lengths [m] of the embedded 3-DOF RRR articulated arm:
// - Base pedestal + turret brings shoulder pitch joint2 to world z0 = 0.12 + 0.18 = 0.30 m.
// - Upper arm length L1 = 0.35 m (visual span [0.05, 0.32] m gives 10 mm shoulder and 30 mm elbow clearance).
// - Forearm length L2 = 0.30 m (visual span [0.00, 0.30] m, distal TCP at local [0.30, 0, 0]).
// - Joint axes: joint1 = +Z (waist yaw), joint2 = -Y (shoulder pitch up), joint3 = -Y (elbow pitch up).
const Z_SHOULDER: f64 = 0.30;
const L1: f64 = 0.35;
const L2: f64 = 0.30;

// Target joint angles [rad] reached smoothly over t in [0.1, 1.1] s:
//   q1 = +30 deg (+pi/6), q2 = +30 deg (+pi/6), q3 = -60 deg (-pi/3) -> q2 + q3 = -30 deg.
const Q1_TARGET: f64 = PI / 6.0;
const Q2_TARGET: f64 = PI / 6.0;
const Q3_TARGET: f64 = -PI / 3.0;

const URDF_3DOF_ARM: &str = r#"<?xml version="1.0"?>
<robot name="arm_3dof">
  <link name="base_link">
    <inertial>
      <mass value="4.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0.06"/>
      <geometry><cylinder radius="0.08" length="0.12"/></geometry>
    </visual>
  </link>
  <link name="shoulder_link">
    <inertial>
      <origin xyz="0 0 0.08"/>
      <mass value="1.5"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.004"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0.09"/>
      <geometry><box size="0.08 0.08 0.18"/></geometry>
    </visual>
  </link>
  <link name="upper_arm">
    <inertial>
      <origin xyz="0.175 0 0"/>
      <mass value="1.2"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.015" iyz="0" izz="0.015"/>
    </inertial>
    <visual>
      <origin xyz="0.185 0 0"/>
      <geometry><box size="0.27 0.05 0.05"/></geometry>
    </visual>
  </link>
  <link name="forearm">
    <inertial>
      <origin xyz="0.15 0 0"/>
      <mass value="0.8"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.008" iyz="0" izz="0.008"/>
    </inertial>
    <visual>
      <origin xyz="0.15 0 0"/>
      <geometry><box size="0.30 0.04 0.04"/></geometry>
    </visual>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="shoulder_link"/>
    <origin xyz="0 0 0.12"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14159" upper="3.14159" effort="50" velocity="5"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="shoulder_link"/>
    <child link="upper_arm"/>
    <origin xyz="0 0 0.18"/>
    <axis xyz="0 -1 0"/>
    <limit lower="-1.5708" upper="1.5708" effort="40" velocity="5"/>
  </joint>
  <joint name="joint3" type="revolute">
    <parent link="upper_arm"/>
    <child link="forearm"/>
    <origin xyz="0.35 0 0"/>
    <axis xyz="0 -1 0"/>
    <limit lower="-2.0944" upper="2.0944" effort="30" velocity="5"/>
  </joint>
</robot>
"#;

/// Bolted steel base plate under the imported robot.
fn plate_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let mut shapes = vec![("Plate", cyl([0.0, 0.0, 0.0], [0.0, 0.0, 0.018], 0.12))];
    for (name, x, y) in
        [("Bolt 1", 0.074, 0.074), ("Bolt 2", -0.074, 0.074), ("Bolt 3", -0.074, -0.074), ("Bolt 4", 0.074, -0.074)]
    {
        shapes.push((name, cyl([x, y, 0.016], [x, y, 0.027], 0.01)));
    }
    cad_union("BasePlate", shapes)
}

/// Turnkey 3-DOF articulated RRR robot arm imported directly from an embedded URDF XML string via
/// [`import_robot_from_str`] with closed-form forward-kinematics verification.
///
/// Analytic forward kinematics (z_0 = 0.30 m, L_1 = 0.35 m, L_2 = 0.30 m):
///   p_elbow(q1, q2) = [L1*cos(q2)*cos(q1), L1*cos(q2)*sin(q1), z0 + L1*sin(q2)]
///   p_TCP(q1, q2, q3) = [(L1*cos(q2) + L2*cos(q2+q3))*cos(q1),
///                        (L1*cos(q2) + L2*cos(q2+q3))*sin(q1),
///                        z0 + L1*sin(q2) + L2*sin(q2+q3)]
/// - At zero pose q = (0, 0, 0):
///     elbow (`forearm` ref origin) = (0.3500, 0.0000, 0.3000) m,
///     distal `TCP`                 = (0.6500, 0.0000, 0.3000) m.
/// - At target pose q* = (+30 deg, +30 deg, -60 deg) held for t in [1.1, 1.5] s:
///     elbow (`forearm` ref origin) = (0.2625, 0.1516, 0.4750) m,
///     distal `TCP`                 = (0.4875, 0.2815, 0.3250) m.
pub fn build() -> Project {
    let r_elbow = L1 * Q2_TARGET.cos();
    let x_elbow = r_elbow * Q1_TARGET.cos();
    let y_elbow = r_elbow * Q1_TARGET.sin();
    let z_elbow = Z_SHOULDER + L1 * Q2_TARGET.sin();

    let r_tcp = L1 * Q2_TARGET.cos() + L2 * (Q2_TARGET + Q3_TARGET).cos();
    let x_tcp = r_tcp * Q1_TARGET.cos();
    let y_tcp = r_tcp * Q1_TARGET.sin();
    let z_tcp = Z_SHOULDER + L1 * Q2_TARGET.sin() + L2 * (Q2_TARGET + Q3_TARGET).sin();

    let opts = RobotImportOptions {
        controller: RobotControllerKind::None,
        add_contact_sensors: false,
        model_name: Some("URDF 3-DOF articulated robot arm import".into()),
    };
    let (mut proj, _report) = import_robot_from_str(URDF_3DOF_ARM, RobotFormat::Urdf, &opts)
        .expect("embedded 3-DOF URDF robot must import cleanly");

    proj.description = format!(
        "Turnkey 3-DOF articulated RRR robot arm imported directly from an embedded compact URDF XML \
         string via omp_core::robotics::import_robot::import_robot_from_str (base_link fixed pedestal, \
         waist yaw joint1 along +Z at z = 0.12 m, shoulder pitch joint2 along -Y at z_0 = {Z_SHOULDER:.2} m, \
         upper_arm L_1 = {L1:.2} m, elbow pitch joint3 along -Y, forearm L_2 = {L2:.2} m). Three Angle-mode \
         rotary drives (Drive1, Drive2, Drive3, Free guide alongside the imported URDF revolute joints) \
         slew smoothly over t in [0.1, 1.1] s from zero pose to q* = (+30 deg, +30 deg, -60 deg) and hold \
         to t = 1.5 s while a distal Point Probe (TCP at local [0.30, 0, 0] on forearm) records the end-effector. \
         Analytic forward kinematics check: at q = (0, 0, 0), elbow = (0.3500, 0.0000, 0.3000) m and \
         TCP = (0.6500, 0.0000, 0.3000) m; at q* = (pi/6, pi/6, -pi/3), \
         p_elbow = (L_1*cos(q2)*cos(q1), L_1*cos(q2)*sin(q1), z_0 + L_1*sin(q2)) = \
         ({x_elbow:.4}, {y_elbow:.4}, {z_elbow:.4}) m and \
         p_TCP = ((L_1*cos(q2) + L_2*cos(q2+q3))*cos(q1), (L_1*cos(q2) + L_2*cos(q2+q3))*sin(q1), \
         z_0 + L_1*sin(q2) + L_2*sin(q2+q3)) = ({x_tcp:.4}, {y_tcp:.4}, {z_tcp:.4}) m. \
         Plot TCP | position x / y / z, forearm | position x / y / z and Drive1..3 | angle."
    );

    let mut b = B { p: proj };
    b.note(
        40.0,
        20.0,
        "Built directly from an embedded 3-DOF RRR URDF XML string via import_robot_from_str; Drive1..3 slew to (30, 30, -60) deg to verify exact 3D forward kinematics at TCP = (0.4875, 0.2815, 0.3250) m.",
    );

    let comp_id = |p: &Project, name: &str| -> u32 {
        p.components
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("imported URDF missing component '{name}'"))
            .id
    };
    let base_id = comp_id(&b.p, "base_link");
    let shoulder_id = comp_id(&b.p, "shoulder_link");
    let upper_id = comp_id(&b.p, "upper_arm");
    let forearm_id = comp_id(&b.p, "forearm");

    // Assign cohesive metallic materials and add a grounded floor + base mounting plate
    b.p.comp_mut(base_id).unwrap().material = Some("steel_s355".into());
    b.p.comp_mut(shoulder_id).unwrap().material = Some("steel_aisi304".into());
    b.p.comp_mut(upper_id).unwrap().material = Some("al_6061_t6".into());
    b.p.comp_mut(forearm_id).unwrap().material = Some("cfrp_t300_epoxy".into());
    let floor = b.add("floor", "Floor", 80.0, 400.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.25, 0.10, -0.025], [1.20, 0.90, 0.05], [0.0; 3]));
    let plate = b.add("body", "BasePlate", 80.0, 320.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(plate, plate_asset());
    b.p.comp_mut(plate).unwrap().material = Some("steel_s355".into());

    // Angle-mode joint drives (Free guide because the imported URDF revolute joints carry the 5 constraints)
    let d1 = b.add(
        "motor_rot",
        "Drive1",
        180.0,
        280.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Free")),
            ("pos", v3(0.0, 0.0, 0.12)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Step { t0: 0.1, y0: 0.0, t1: 1.1, y1: Q1_TARGET })),
        ],
    );
    b.con(d1, "rotor", shoulder_id, "frame");
    b.con(d1, "stator", base_id, "frame");

    let d2 = b.add(
        "motor_rot",
        "Drive2",
        380.0,
        280.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Free")),
            ("pos", v3(0.0, 0.0, Z_SHOULDER)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.1, y0: 0.0, t1: 1.1, y1: Q2_TARGET })),
        ],
    );
    b.con(d2, "rotor", upper_id, "frame");
    b.con(d2, "stator", shoulder_id, "frame");

    let d3 = b.add(
        "motor_rot",
        "Drive3",
        580.0,
        280.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Free")),
            ("pos", v3(L1, 0.0, Z_SHOULDER)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.1, y0: 0.0, t1: 1.1, y1: Q3_TARGET })),
        ],
    );
    b.con(d3, "rotor", forearm_id, "frame");
    b.con(d3, "stator", upper_id, "frame");

    // Distal tool-center-point probe at x = +L2 in forearm's link frame
    let tcp = b.add("point_probe", "TCP", 780.0, 120.0, &[("point", v3(L2, 0.0, 0.0))]);
    b.con(tcp, "at", forearm_id, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    // URDF <limit> tags activate joint limits, which use the linearized Euler integrator cleanly
    s.integrator = Integrator::EulerImplicitLinearized;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 1.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
