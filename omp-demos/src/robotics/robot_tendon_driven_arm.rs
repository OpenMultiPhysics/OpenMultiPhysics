//! Antagonistic tendon-driven articulated arm with a `mimic_joint`-synchronized 2-jaw parallel gripper.
use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

// Physical parameters (SI):
// Vertical-plane 1-DOF articulated arm rotating about -Y (positive theta lifts the arm upward from +X):
// - Arm: length L = 0.40 m, mass m_a = 1.20 kg, CoM at (0.20, 0, 0) m.
// - Two parallel gripper jaws carried at the distal tip (x = 0.42 m, y = +-0.04 m, each m_j = 0.15 kg).
//   Combined mass M = 1.50 kg, combined CoM along Arm +X at x_cm = (1.20*0.20 + 0.30*0.42)/1.50 = 0.244 m.
//   Gravity holding torque: tau_g(theta) = M * g * x_cm * cos(theta) = 3.5905 * cos(theta) N*m.
// - Antagonistic flexor/extensor Spatial Tendons wrap >= 90 deg around a fixed joint drum of radius
//   R_p = 0.05 m (mu = 0), giving exact constant moment arms +R_p and -R_p across all arm angles:
//     tau_tendon = R_p * (T_flex - T_ext).
// - Each tendon has k = 20 kN/m, c = 1000 N*s/m (rotational stiffness K_th = 2*k*R_p^2 = 100 N*m/rad,
//   damping C_th = 2*c*R_p^2 = 5.0 N*m*s/rad -> zeta ~ 0.73).
// - Parallel-jaw gripper: JawMaster (motor_lin Position along +Y) closes JawL by -0.025 m over
//   t in [1.5, 2.3] s; GripperMimic (mimic_joint, ratio = -1.0, kp = 20 kN/m, kd = 100 N*s/m, bilateral)
//   drives JawSlave (prismatic on JawR) to +0.025 m so the jaw gap closes symmetrically from 80 mm to 30 mm.
const L_ARM: f64 = 0.40;
const M_ARM: f64 = 1.20;
const M_JAW: f64 = 0.15;
const X_JAW: f64 = 0.42;
const Y_JAW: f64 = 0.04;
const R_PULLEY: f64 = 0.05;
const K_TENDON: f64 = 2.0e4;
const C_TENDON: f64 = 1.0e3;
const G: f64 = 9.81;

/// Elbow pulley: groove for the two tendons between its flanges, on a shaft held by the column brackets.
fn drum_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    cad_union(
        "JointDrum",
        vec![
            ("Groove floor", cyl([0.0, -0.022, 0.0], [0.0, 0.022, 0.0], R_PULLEY - 0.003)),
            ("Flange left", cyl([0.0, -0.036, 0.0], [0.0, -0.02, 0.0], R_PULLEY + 0.008)),
            ("Flange right", cyl([0.0, 0.02, 0.0], [0.0, 0.036, 0.0], R_PULLEY + 0.008)),
            ("Shaft", cyl([0.0, -0.064, 0.0], [0.0, 0.064, 0.0], 0.012)),
        ],
    )
}

/// Forearm from the elbow to the gripper rail, with the two tendon horns at the elbow.
fn arm_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Arm",
        vec![
            ("Beam", Union, block([0.0, 0.0, 0.0], [0.4, 0.052, 0.046])),
            ("Elbow boss", Union, cyl([-0.2, -0.033, 0.0], [-0.2, 0.033, 0.0], 0.03)),
            ("Horn", Union, block([0.0, 0.0, 0.0], [0.036, 0.036, 0.112])),
            ("Gripper rail", Union, block([0.208, 0.0, 0.0], [0.016, 0.11, 0.036])),
            ("Wrist block", Union, block([0.18, 0.0, 0.0], [0.04, 0.06, 0.052])),
            ("Pocket 1", Subtract, block([-0.09, 0.0, 0.0], [0.11, 0.06, 0.022])),
            ("Pocket 2", Subtract, block([0.09, 0.0, 0.0], [0.11, 0.06, 0.022])),
        ],
    )
}

/// Slender post on a foot plate that carries the workpiece; `top` is its height above the elbow.
fn stand_asset(top: f64) -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    cad_union(
        "TargetStand",
        vec![
            ("Foot plate", cyl([0.0, 0.0, -0.30], [0.0, 0.0, -0.288], 0.045)),
            ("Post", cyl([0.0, 0.0, -0.29], [0.0, 0.0, top], 0.01)),
            ("Seat", cyl([0.0, 0.0, top - 0.008], [0.0, 0.0, top], 0.018)),
        ],
    )
}

/// Antagonistic tendon-actuated arm with a bilateral `mimic_joint` 2-jaw parallel gripper.
///
/// Analytic reference (M = 1.50 kg, x_cm = 0.244 m, R_p = 0.05 m, k = 20 kN/m, g = 9.81 m/s^2):
/// - Initial antagonistic pretension (p_flex(0) = 5.5905 mm, p_ext(0) = 2.000 mm) yields
///   T_flex(0) = 111.81 N, T_ext(0) = 40.00 N -> tau_tendon(0) = 0.05*(111.81 - 40.00) = 3.5905 N*m
///   = tau_g(0), holding the arm in exact horizontal equilibrium at theta = 0 deg.
/// - Push-pull winch payout ramp over t in [0.2, 1.4] s to p_flex = +32.0 mm, p_ext = -22.0 mm lifts
///   the arm to static equilibrium where R_p * k * (p_flex - p_ext - 2*R_p*theta) = M*g*x_cm*cos(theta):
///     theta_eq = 0.50864 rad (29.14 deg),
///     T_flex = 131.36 N, T_ext = 68.64 N (both strictly taut co-contraction),
///     tau_tendon = 0.05 * (131.36 - 68.64) = 3.1359 N*m = tau_g(theta_eq).
/// - Gripper closure over t in [1.5, 2.3] s moves JawMaster from 0 to -25.0 mm while GripperMimic
///   (ratio = -1.0, kp = 20 kN/m, kd = 100 N*s/m) drives JawSlave from 0 to +25.0 mm with symmetry
///   error |q_slave + q_master| = |GripperMimic | error| < 0.1 mm (well below 1 mm).
pub fn build() -> Project {
    let mut b = B::new(
        "Tendon-driven arm with mimic-joint parallel gripper",
        "A 1-DOF vertical-plane articulated arm (Arm: L = 0.40 m, 1.20 kg; distal parallel-jaw \
         gripper carrying JawL and JawR, 0.15 kg each at x = 0.42 m -> total M = 1.50 kg, x_cm = \
         0.244 m) is actuated by an antagonistic pair of pure-Rust Spatial Tendons (FlexorTendon \
         and ExtensorTendon, k = 20 kN/m, c = 1000 N·s/m) wrapped 90 deg in opposite directions \
         around a fixed R = 0.05 m joint drum (exact constant lever arm +-0.05 m). Coordinated \
         push-pull payout ramps over 0.2 to 1.4 s (flexor 5.59 -> 32.0 mm, extensor 2.00 -> -22.0 mm) \
         lift the arm while maintaining co-contraction tension in both cables. Once elevated, a \
         Linear Actuator (JawMaster, Position mode) closes JawL by -25 mm over 1.5 to 2.3 s while \
         a bilateral Mimic Joint (GripperMimic, ratio = -1.0, kp = 20 kN/m, kd = 100 N·s/m) \
         synchronizes JawSlave (prismatic on JawR) in exact opposing motion (gap 80 -> 30 mm). \
         Analytic check (g = 9.81 m/s^2): equilibrium lift angle is theta_eq = 0.5086 rad (29.14 deg) \
         with T_flex = 131.36 N and T_ext = 68.64 N, satisfying exact tendon-gravity torque balance \
         R*(T_flex - T_ext) = 3.136 N·m = M*g*x_cm*cos(theta_eq); gripper symmetry error satisfies \
         |q_slave + q_master| < 0.1 mm (well below 1 mm). Plot ElbowJoint | angle, FlexorTendon | \
         tension_end, ExtensorTendon | tension_end, GripperMimic | master_coord, slave_coord and error.",
    );

    b.note(
        60.0,
        20.0,
        "Antagonistic Flexor/Extensor Spatial Tendons (R = 0.05 m drum) lift the arm to 29.14 deg (tau_tendon = 3.136 N·m = tau_g), then GripperMimic (ratio = -1) closes JawL and JawR symmetrically (|e| < 0.1 mm).",
    );

    // Exact initial flexor payout for zero-sag static equilibrium at theta = 0 (with p_ext0 = 0.002 m)
    let m_tot = M_ARM + 2.0 * M_JAW;
    let x_cm = (M_ARM * 0.5 * L_ARM + 2.0 * M_JAW * X_JAW) / m_tot;
    let tau_g0 = m_tot * G * x_cm;
    let p_ext0 = 0.002;
    let p_flex0 = p_ext0 + tau_g0 / (R_PULLEY * K_TENDON);

    // ------------------------------------------------------------------ 3D arm & gripper mechanics
    let base = b.add("ground", "Base", 80.0, 280.0, &[]);

    let floor = b.add("floor", "Floor", 80.0, 440.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.20, 0.0, -0.325], [0.90, 0.50, 0.05], [0.0; 3]));

    // Grounded support column holding JointDrum and tendon winch anchors down to Floor (z = -0.30 m)
    let base_col = b.add("body", "BaseColumn", -100.0, 280.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(
        base_col,
        GeometryAsset {
            name: "BaseColumn".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Box {
                    center: pv3([-0.085, 0.0, -0.01]),
                    size: pv3([0.05, 0.09, 0.58]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([-0.05, 0.0, -0.29]),
                    size: pv3([0.16, 0.16, 0.02]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([-0.03, 0.05, 0.0]),
                    size: pv3([0.10, 0.018, 0.06]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([-0.03, -0.05, 0.0]),
                    size: pv3([0.10, 0.018, 0.06]),
                    rot_deg: pv3([0.0; 3]),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(base_col).unwrap().material = Some("steel_s355".into());

    let drum = b.add(
        "body",
        "JointDrum",
        80.0,
        140.0,
        &[
            ("mass", n(2.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("fixed", yes()),
        ],
    );
    b.set_geom(drum, drum_asset());
    b.p.comp_mut(drum).unwrap().material = Some("steel_aisi304".into());

    let arm = b.add(
        "body",
        "Arm",
        400.0,
        280.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_ARM)),
            // of the union of a 0.4 x 0.06 x 0.05 m beam, the tendon horns and the gripper rail
            ("com", v3(0.0098078146, 0.0, 0.0)),
            ("inertia", v3(0.00073912367, 0.016983154, 0.017016635)),
            ("pos", v3(0.5 * L_ARM, 0.0, 0.0)),
        ],
    );
    b.set_geom(arm, arm_asset());
    b.p.comp_mut(arm).unwrap().material = Some("al_6061_t6".into());

    // Revolute elbow joint along -Y so positive angle lifts Arm upward toward +Z
    let elbow = b.add(
        "revolute",
        "ElbowJoint",
        240.0,
        280.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, -1.0, 0.0))],
    );
    b.con(elbow, "A", arm, "frame");
    b.con(elbow, "B", base, "frame");

    // 2-jaw parallel gripper mounted cleanly past the arm tip rail (0 mm clip, preserving X_JAW = 0.42 m CoM)
    // mass properties of a solid box 50 x 15 x 30 mm whose center is 15 mm ahead of the jaw frame
    let jaw_inertia = v3(
        M_JAW * (0.015 * 0.015 + 0.03 * 0.03) / 12.0,
        M_JAW * (0.05 * 0.05 + 0.03 * 0.03) / 12.0,
        M_JAW * (0.05 * 0.05 + 0.015 * 0.015) / 12.0,
    );
    let jaw_l = b.add(
        "body",
        "JawL",
        740.0,
        210.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_JAW)),
            ("com", v3(0.015, 0.0, 0.0)),
            ("inertia", jaw_inertia.clone()),
            ("pos", v3(X_JAW, Y_JAW, 0.0)),
        ],
    );
    b.p.comp_mut(jaw_l).unwrap().material = Some("cfrp_t300_epoxy".into());
    let finger = import_step(&mut b, jaw_l, "gripper_finger");

    let jaw_r = b.add(
        "body",
        "JawR",
        740.0,
        350.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_JAW)),
            ("com", v3(0.015, 0.0, 0.0)),
            ("inertia", jaw_inertia),
            ("pos", v3(X_JAW, -Y_JAW, 0.0)),
        ],
    );
    b.p.comp_mut(jaw_r).unwrap().material = Some("cfrp_t300_epoxy".into());
    b.bind_geom(jaw_r, finger);

    // Target workpiece seated on a slender grounded pedestal at the elevated equilibrium grasp pose (theta = 29.14 deg)
    let th_eq = 0.50864_f64;
    let wp_x = 0.44 * th_eq.cos();
    let wp_z = 0.44 * th_eq.sin();
    let wp = b.add("body", "Workpiece", 920.0, 280.0, &[("fixed", yes()), ("pos", v3(wp_x, 0.0, wp_z))]);
    b.set_geom(wp, cyl_asset("Workpiece", [0.0, 0.0, -0.025], [0.0, 0.0, 0.025], 0.012));
    b.p.comp_mut(wp).unwrap().material = Some("brass_c360".into());
    let wp_stand = b.add("body", "TargetStand", 920.0, 400.0, &[("fixed", yes()), ("pos", v3(wp_x, 0.0, 0.0))]);
    b.set_geom(wp_stand, stand_asset(wp_z - 0.025));
    b.p.comp_mut(wp_stand).unwrap().material = Some("steel_s355".into());

    let jaw_master = b.add(
        "motor_lin",
        "JawMaster",
        570.0,
        210.0,
        &[
            ("mode", ch("Position")),
            ("pos", v3(X_JAW, Y_JAW, 0.0)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("guide", ch("Prismatic")),
            ("fn", f(FnSpec::Step { t0: 1.5, y0: 0.0, t1: 2.3, y1: -0.025 })),
        ],
    );
    let jaw_slave = b.add(
        "prismatic",
        "JawSlave",
        570.0,
        350.0,
        &[("pos", v3(X_JAW, -Y_JAW, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
    );

    b.con(jaw_master, "slider", jaw_l, "frame");
    b.con(jaw_master, "guide", arm, "frame");
    b.con(jaw_slave, "A", jaw_r, "frame");
    b.con(jaw_slave, "B", arm, "frame");

    // ------------------------------------------------------------------ Antagonistic spatial tendons
    // Flexor wraps +90 deg over TOP (+Z) of JointDrum (side=+1 about +Y) -> positive lifting torque +R*T_flex
    let flexor_path = format!(
        r#"[{{"kind":"anchor","body":"ground","pos":[{x0},0.0,-0.25]}},{{"kind":"roller","body":"JointDrum","pos":[0.0,0.0,0.0],"axis":[0.0,1.0,0.0],"radius":{R_PULLEY},"mu":0.0,"side":1,"capstan":true}},{{"kind":"anchor","body":"Arm","pos":[0.0,0.0,{R_PULLEY}]}}]"#,
        x0 = -R_PULLEY,
    );
    // Extensor wraps -90 deg under BOTTOM (-Z) of JointDrum (side=-1 about +Y) -> negative lowering torque -R*T_ext
    let extensor_path = format!(
        r#"[{{"kind":"anchor","body":"ground","pos":[{x0},0.0,0.25]}},{{"kind":"roller","body":"JointDrum","pos":[0.0,0.0,0.0],"axis":[0.0,1.0,0.0],"radius":{R_PULLEY},"mu":0.0,"side":-1,"capstan":true}},{{"kind":"anchor","body":"Arm","pos":[0.0,0.0,{z_arm}]}}]"#,
        x0 = -R_PULLEY,
        z_arm = -R_PULLEY,
    );

    let _flexor = b.add(
        "spatial_tendon",
        "FlexorTendon",
        300.0,
        110.0,
        &[
            ("path_json", txt(&flexor_path)),
            ("stiffness", n(K_TENDON)),
            ("damping", n(C_TENDON)),
            ("rest_length", n(0.0)),
            ("v_eps", n(1.0e-3)),
            ("winch_radius", n(0.02)),
            ("payout", f(FnSpec::Step { t0: 0.2, y0: p_flex0, t1: 1.4, y1: 0.032 })),
        ],
    );
    let _extensor = b.add(
        "spatial_tendon",
        "ExtensorTendon",
        300.0,
        430.0,
        &[
            ("path_json", txt(&extensor_path)),
            ("stiffness", n(K_TENDON)),
            ("damping", n(C_TENDON)),
            ("rest_length", n(0.0)),
            ("v_eps", n(1.0e-3)),
            ("winch_radius", n(0.02)),
            ("payout", f(FnSpec::Step { t0: 0.2, y0: p_ext0, t1: 1.4, y1: -0.022 })),
        ],
    );

    // ------------------------------------------------------------------ Bilateral gripper mimic coupler
    let _mimic = b.add(
        "mimic_joint",
        "GripperMimic",
        570.0,
        460.0,
        &[
            ("master", txt("JawMaster")),
            ("slave", txt("JawSlave")),
            ("ratio", n(-1.0)),
            ("offset", n(0.0)),
            ("kp", n(2.0e4)),
            ("kd", n(100.0)),
            ("max_effort", n(0.0)),
            ("bilateral", yes()),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 2.4;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    b.p
}
