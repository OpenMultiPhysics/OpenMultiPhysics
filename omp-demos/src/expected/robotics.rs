//! Expected values of the robot examples (topic "Robotics").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- two-link arm in a vertical plane (5 kg / 0.5 m and 3 kg / 0.4 m links, g = 9.81), target q1 = 60 deg, q2 = -45 deg.
    // Holding torques g1 = (m1 l1 / 2 + m2 l1) g cos q1 + m2 l2 / 2 g cos(q1 + q2) = 19.17 N m and g2 = m2 l2 / 2 g cos(q1 + q2) = 5.685 N m.
    // Case 0, PD only: it settles where K (q_d - q) = g(q) (solved by iteration: q1 = 57.0686 deg, q2 = -47.2151 deg, holding torques 20.465 and 5.799 N m).
    ex("robot_two_link_pd", 0, "Shoulder", "angle", Stat::Final, 0.9960349, Tol::Rel(1e-3), "PD only: 400 (q1d - q1) = g1(q) settles at 57.0686 deg"),
    ex("robot_two_link_pd", 0, "Elbow", "angle", Stat::Final, -0.8240593, Tol::Rel(1e-3), "PD only: 150 (q2d - q2) = g2(q) settles at -47.2151 deg"),
    ex("robot_two_link_pd", 0, "Shoulder", "torque", Stat::Final, 20.46508, Tol::Rel(5e-3), "PD only: holding torque g1 at the settled angles"),
    ex("robot_two_link_pd", 0, "Elbow", "torque", Stat::Final, 5.799173, Tol::Rel(5e-3), "PD only: holding torque g2 at the settled angles"),
    // Case 1, PD with gravity feed-forward: no steady error, torque equal to the gravity torque at the target.
    ex("robot_two_link_pd", 1, "Shoulder", "angle", Stat::Final, 1.047198, Tol::Abs(1e-5), "feed-forward removes the steady error: q1 = 60 deg"),
    ex("robot_two_link_pd", 1, "Elbow", "angle", Stat::Final, -0.785398, Tol::Abs(1e-5), "feed-forward removes the steady error: q2 = -45 deg"),
    ex("robot_two_link_pd", 1, "Shoulder", "torque", Stat::Final, 19.17419, Tol::Rel(1e-3), "holding torque g1 at the target"),
    ex("robot_two_link_pd", 1, "Elbow", "torque", Stat::Final, 5.685439, Tol::Rel(1e-3), "holding torque g2 at the target"),
    // Case 2, PID: the integral action removes the offset; 1e-3 rad after 5 s (the integral converges slowly).
    ex("robot_two_link_pd", 2, "Shoulder", "angle", Stat::Final, 1.047198, Tol::Abs(1e-3), "PID removes the steady error: q1 = 60 deg"),
    ex("robot_two_link_pd", 2, "Elbow", "angle", Stat::Final, -0.785398, Tol::Abs(1e-3), "PID removes the steady error: q2 = -45 deg"),
    ex("robot_two_link_pd", 2, "Shoulder", "torque", Stat::Final, 19.17419, Tol::Rel(5e-3), "holding torque g1 once the integral has settled"),
    // --- cart-pole with LQR (K = [-10, -12.609, -84.845, -20.577], 8 deg initial tilt). Reference: the nonlinear equations of motion
    // (M + m) x'' + m l cos(th) th'' - m l th'^2 sin(th) = u, (I_c + m l^2) th'' + m l cos(th) x'' = m g l sin(th), l = L / 2, integrated independently with RK4:
    // peak force 11.847 N, peak cart excursion 0.2004 m, final x = -0.0012 m, final tilt -0.0123 deg after 5 s.
    ex("robot_cartpole_lqr", 0, "CartDrive", "force", Stat::Max, 11.8466, Tol::Rel(0.01), "peak LQR force of the nonlinear cart-pole"),
    ex("robot_cartpole_lqr", 0, "Cart", "position x", Stat::Max, 0.20038, Tol::Rel(0.01), "peak cart excursion of the non-minimum-phase catch"),
    ex("robot_cartpole_lqr", 0, "Cart", "position x", Stat::Final, 0.0, Tol::Abs(5e-3), "cart returns to x = 0"),
    ex("robot_cartpole_lqr", 0, "Pole", "orientation pitch (Y)", Stat::Max, 8.0, Tol::Abs(1e-6), "released at the 8 deg tilt"),
    ex("robot_cartpole_lqr", 0, "Pole", "orientation pitch (Y)", Stat::Final, 0.0, Tol::Abs(0.05), "pole upright again: closed-loop poles -1.29 +/- 1.10j, -3.22, -18.94 rad/s"),
    // --- differential-drive robot, wheel radius 0.2 m, track 0.4 m: v = r (w_R + w_L) / 2, yaw rate = r (w_R - w_L) / b (rolling without slip)
    ex("robot_diff_drive", 0, "Chassis", "speed |v|", Stat::At(2.5), 1.0, Tol::Rel(0.02), "straight run at 10 rad/s: v = 0.2 m x 10 rad/s = 1 m/s"),
    ex("robot_diff_drive", 0, "Chassis", "angular velocity z", Stat::Mean(4.5, 6.5), 1.0, Tol::Rel(0.03), "turn at 8 / 12 rad/s: yaw rate 0.2 x (12 - 8) / 0.4 = 1 rad/s"),
    ex("robot_diff_drive", 0, "Chassis", "position x", Stat::Final, 1.77, Tol::Abs(0.06), "end point of the commanded path (ideal kinematics), x"),
    ex("robot_diff_drive", 0, "Chassis", "position y", Stat::Final, 1.22, Tol::Abs(0.06), "end point of the commanded path (ideal kinematics), y"),
    ex(
        "robot_diff_drive",
        0,
        "Chassis",
        "orientation yaw (Z)",
        Stat::Final,
        4.50 * 180.0 / 3.141592653589793 - 360.0,
        Tol::Abs(2.0),
        "final heading 4.50 rad = 257.8 deg, reported wrapped to (-180, 180]",
    ),
    // --- parallel-jaw gripper with bilateral mimic joint (ratio = -1, k_p = 20 kN/m, F_cmd = 20 N, payload m = 0.40 kg, lift +80 mm):
    // bilateral virtual-work split gives F_n = F_cmd / 2 = 10.00 N per jaw and steady mimic error F_n / k_p = 0.50 mm;
    // payload rises from 0.040 to 0.120 m, and total vertical friction shear across both jaws balances -m g = -3.924 N.
    ex("mimic_parallel_gripper", 0, "JawL_Contact", "fn", Stat::Mean(1.35, 1.6), 10.0, Tol::Rel(2e-3), "bilateral mimic virtual-work pinch force F_cmd / 2 on left jaw"),
    ex("mimic_parallel_gripper", 0, "JawR_Contact", "fn", Stat::Mean(1.35, 1.6), 10.0, Tol::Rel(2e-3), "bilateral mimic virtual-work pinch force F_cmd / 2 on right jaw"),
    ex("mimic_parallel_gripper", 0, "GripperMimic", "error", Stat::Mean(1.35, 1.6), 5.0e-4, Tol::Rel(5e-3), "steady mimic compliance error e = F_n / k_p = 10 / 20000 = 0.50 mm"),
    ex("mimic_parallel_gripper", 0, "Payload", "position z", Stat::Final, 0.120, Tol::Abs(5e-4), "lifted payload CoM height 0.040 + 0.080 = 0.120 m with zero slip"),
    ex(
        "mimic_parallel_gripper",
        0,
        "Jaws",
        "total vertical shear",
        Stat::SumChannels(&[("JawL_Contact", "fz"), ("JawR_Contact", "fz")], &Stat::Mean(1.35, 1.6)),
        -0.40 * 9.81,
        Tol::Rel(2e-3),
        "combined vertical friction shear on both jaws balances payload weight -m g = -3.924 N",
    ),
    // --- two-link horizontal arm under elbow joint-space impedance step (20 deg = 0.349066 rad at t = 0.10 s):
    // I_elbow(m_pay) = 0.080253 + 0.16064 m_pay; 2nd-order response:
    // Case 0 (zeta = 0.250): overshoot 44.45 % -> peak 0.50423 rad, damped period T_d = 0.5200 s (1.5 % covers finite shoulder compliance).
    // Case 1 (zeta = 0.700): overshoot 4.60 % -> peak 0.36512 rad (1 % covers 2 ms step ramp and 2 ms derivative filter).
    // Case 2 (zeta = 1.200): overdamped, zero overshoot -> peak and final = 0.349066 rad.
    ex("robot_joint_impedance_cases", 0, "Elbow", "angle", Stat::Max, 0.50423, Tol::Rel(5e-3), "underdamped (zeta = 0.25) 20 deg step peak: 0.34907 (1 + 0.4445)"),
    ex("robot_joint_impedance_cases", 0, "Elbow", "angle", Stat::Period(0.14), 0.52001, Tol::Rel(1.5e-2), "underdamped (zeta = 0.25) damped period 2 pi / (w_n sqrt(1 - zeta^2))"),
    ex("robot_joint_impedance_cases", 1, "Elbow", "angle", Stat::Max, 0.36512, Tol::Rel(1e-2), "nominal damped (zeta = 0.70) 20 deg step peak: 0.34907 (1 + 0.0460)"),
    ex("robot_joint_impedance_cases", 2, "Elbow", "angle", Stat::Max, 0.349066, Tol::Rel(2e-3), "overdamped (zeta = 1.20) zero-overshoot maximum equals 20 deg step"),
    ex("robot_joint_impedance_cases", 2, "Elbow", "angle", Stat::Final, 0.349066, Tol::Rel(2e-3), "overdamped (zeta = 1.20) settles to 20 deg step"),
    // --- planar 2R live IK circular TCP tracking: center (0.40, 0.40) m, radius 0.10 m, start/end (0.50, 0.40) m;
    // ctl_ik converges below 1e-7 m; TCP sweeps x in [0.30, 0.50] m and y in [0.30, 0.50] m (1 mm covers dynamic PI servo lag).
    ex("robot_ik_pose_tracking", 0, "IK", "pos_err", Stat::Max, 0.0, Tol::Abs(1e-7), "Levenberg-Marquardt IK residual < 1e-7 m at every step"),
    ex("robot_ik_pose_tracking", 0, "TcpProbe", "position x", Stat::Min, 0.30, Tol::Abs(1e-3), "circle minimum x = 0.40 - 0.10 m"),
    ex("robot_ik_pose_tracking", 0, "TcpProbe", "position x", Stat::Final, 0.50, Tol::Abs(5e-4), "cycloidal circle returns to x = 0.50 m at t = 4 s"),
    ex("robot_ik_pose_tracking", 0, "TcpProbe", "position y", Stat::Min, 0.30, Tol::Abs(1e-3), "circle minimum y = 0.40 - 0.10 m"),
    ex("robot_ik_pose_tracking", 0, "TcpProbe", "position y", Stat::Max, 0.50, Tol::Abs(1e-3), "circle maximum y = 0.40 + 0.10 m"),
    ex("robot_ik_pose_tracking", 0, "TcpProbe", "position y", Stat::Final, 0.40, Tol::Abs(5e-4), "cycloidal circle returns to y = 0.40 m at t = 4 s"),
    // --- redundant 3R differential IK (CLIK) circular TCP tracking: center (0.33, 0.519615) m, radius 0.12 m;
    // CLIK closes velocity-integration drift keeping |ErrX|, |ErrY| < 0.2 mm across the full 360 deg cycle.
    ex("robot_diff_ik_circle", 0, "ErrX", "out", Stat::MaxAbs, 0.0, Tol::Abs(2e-4), "CLIK x-axis tracking error < 0.2 mm over full circle"),
    ex("robot_diff_ik_circle", 0, "ErrY", "out", Stat::MaxAbs, 0.0, Tol::Abs(2e-4), "CLIK y-axis tracking error < 0.2 mm over full circle"),
    ex("robot_diff_ik_circle", 0, "TcpProbe", "position x", Stat::Min, 0.21, Tol::Abs(2e-4), "circle minimum x = 0.33 - 0.12 m"),
    ex("robot_diff_ik_circle", 0, "TcpProbe", "position x", Stat::Final, 0.45, Tol::Abs(2e-4), "cycloidal circle returns to x = 0.45 m at t = 4 s"),
    ex("robot_diff_ik_circle", 0, "TcpProbe", "position y", Stat::Final, 0.51961524, Tol::Abs(2e-4), "cycloidal circle returns to y = 0.30 sqrt(3) = 0.519615 m at t = 4 s"),
    // --- URDF-imported 3-DOF RRR articulated arm (z_0 = 0.30 m, L_1 = 0.35 m, L_2 = 0.30 m) slewed to q* = (30, 30, -60) deg:
    // exact 3D forward kinematics: elbow = (0.262500, 0.151554, 0.475000) m, TCP = (0.487500, 0.281458, 0.325000) m.
    ex("cad_urdf_robot_import", 0, "TCP", "position x", Stat::Final, 0.4875, Tol::Abs(1e-4), "3-DOF RRR URDF forward kinematics TCP x at (30, 30, -60) deg"),
    ex("cad_urdf_robot_import", 0, "TCP", "position y", Stat::Final, 0.28145826, Tol::Abs(1e-4), "3-DOF RRR URDF forward kinematics TCP y at (30, 30, -60) deg"),
    ex("cad_urdf_robot_import", 0, "TCP", "position z", Stat::Final, 0.3250, Tol::Abs(1e-4), "3-DOF RRR URDF forward kinematics TCP z at (30, 30, -60) deg"),
    ex("cad_urdf_robot_import", 0, "forearm", "position x", Stat::Final, 0.2625, Tol::Abs(1e-4), "3-DOF RRR URDF forward kinematics elbow x at (30, 30, -60) deg"),
    ex("cad_urdf_robot_import", 0, "forearm", "position y", Stat::Final, 0.15155445, Tol::Abs(1e-4), "3-DOF RRR URDF forward kinematics elbow y at (30, 30, -60) deg"),
    ex("cad_urdf_robot_import", 0, "forearm", "position z", Stat::Final, 0.4750, Tol::Abs(1e-4), "3-DOF RRR URDF forward kinematics elbow z at (30, 30, -60) deg"),
    // --- PneuNet soft gripper bending actuator (L = 100 mm, A_cav = 1.8 cm^2, e_arm = 5.5 mm, P_gauge = 40 kPa):
    // ideal-gas closure |P_abs V / (m R T) - 1| < 1e-11 in transient cases 0 & 1;
    // quasi-static case 2 follower-pressure blocked force F_b = P_gauge A_cav e_arm / L = 0.0396 / 0.100 = 0.396 N.
    ex("pneumatic_soft_gripper_bending", 0, "PneuNetFinger", "ideal gas law residual", Stat::Metric, 0.0, Tol::Abs(1e-11), "coupled compressible cavity ideal-gas closure (Dragon Skin 10)"),
    ex("pneumatic_soft_gripper_bending", 1, "PneuNetFinger", "ideal gas law residual", Stat::Metric, 0.0, Tol::Abs(1e-11), "coupled compressible cavity ideal-gas closure (Ecoflex 00-30)"),
    ex(
        "pneumatic_soft_gripper_bending",
        2,
        "PneuNetFinger",
        "final blocked force",
        Stat::Metric,
        40.0e3 * 1.8e-4 * 5.5e-3 / 0.100,
        Tol::Rel(1e-4),
        "follower-pressure bending blocked force P_gauge A_cav e_arm / L = 0.396 N",
    ),
    // --- 6-DOF industrial manipulator arm (21.2 kg total, 1.17 m reach, quintic minimum-jerk trajectory):
    // 3D waypoint dwell at t = 1.5 s: EndEffector CoM = (0.64968, 0.69749, 0.26575) m, torques J2..J5 = 69.311, 29.745, 0.741, 2.355 N m;
    // horizontal home dwell at t = 2.85 s: EndEffector CoM = (1.110, 0.000, 0.200) m, cantilever torques J2 = 83.140, J3 = 31.490, J5 = 3.630 N m.
    ex("robot_6dof_arm_trajectory", 0, "EndEffector", "position x", Stat::At(1.5), 0.64968, Tol::Abs(5e-4), "6-DOF 3D forward kinematics EndEffector CoM x at waypoint dwell"),
    ex("robot_6dof_arm_trajectory", 0, "EndEffector", "position y", Stat::At(1.5), 0.69749, Tol::Abs(5e-4), "6-DOF 3D forward kinematics EndEffector CoM y at waypoint dwell"),
    ex("robot_6dof_arm_trajectory", 0, "EndEffector", "position z", Stat::At(1.5), 0.26575, Tol::Abs(5e-4), "6-DOF 3D forward kinematics EndEffector CoM z at waypoint dwell"),
    ex("robot_6dof_arm_trajectory", 0, "J2", "torque", Stat::At(1.5), 69.311, Tol::Rel(2e-3), "6-DOF static 3D shoulder gravity torque at waypoint dwell"),
    ex("robot_6dof_arm_trajectory", 0, "J3", "torque", Stat::At(1.5), 29.745, Tol::Rel(2e-3), "6-DOF static 3D elbow gravity torque at waypoint dwell"),
    ex("robot_6dof_arm_trajectory", 0, "J4", "torque", Stat::At(1.5), 0.741, Tol::Rel(2e-3), "6-DOF static 3D forearm-roll gravity torque at waypoint dwell"),
    ex("robot_6dof_arm_trajectory", 0, "J5", "torque", Stat::At(1.5), 2.355, Tol::Rel(2e-3), "6-DOF static 3D wrist-pitch gravity torque at waypoint dwell"),
    ex("robot_6dof_arm_trajectory", 0, "EndEffector", "position x", Stat::At(2.85), 1.110, Tol::Abs(5e-4), "6-DOF horizontal home EndEffector CoM x = 1.110 m"),
    ex("robot_6dof_arm_trajectory", 0, "EndEffector", "position z", Stat::At(2.85), 0.200, Tol::Abs(5e-4), "6-DOF horizontal home EndEffector CoM z = 0.200 m"),
    ex("robot_6dof_arm_trajectory", 0, "J2", "torque", Stat::At(2.85), 83.140, Tol::Rel(2e-3), "6-DOF horizontal cantilever shoulder gravity torque sum(m_i g x_i)"),
    ex("robot_6dof_arm_trajectory", 0, "J3", "torque", Stat::At(2.85), 31.490, Tol::Rel(2e-3), "6-DOF horizontal cantilever elbow gravity torque"),
    ex("robot_6dof_arm_trajectory", 0, "J5", "torque", Stat::At(2.85), 3.630, Tol::Rel(2e-3), "6-DOF horizontal cantilever wrist-pitch gravity torque"),
    // --- redundant 7-DOF S-R-S pick-and-place arm with live ctl_ik and NSC parallel gripper:
    // IK converges below 1e-6 m at every step; grasped 0.30 kg payload is carried to y = 0.140 m (2 mm hold slip bound).
    ex("robot_7dof_pick_place", 0, "IK", "pos_err", Stat::Max, 0.0, Tol::Abs(1e-6), "7-DOF live ctl_ik residual < 1e-6 m at every step"),
    ex("robot_7dof_pick_place", 0, "Payload", "position y", Stat::Final, 0.140, Tol::Abs(2e-3), "lifted payload transported cleanly to target y = 0.140 m"),
    // --- 4-DOF articulated arm carrying an ANCF cable harness:
    // exact 3D forward kinematics places ToolProbe at (0.820, 0.000, 0.600) m at home dwell and (0.64151, 0.64151, 0.57818) m at target.
    ex("robot_arm_flexible_cable", 0, "ToolProbe", "position x", Stat::At(0.2), 0.820, Tol::Abs(1e-4), "4-DOF arm home dwell exact forward kinematics x = 0.820 m"),
    ex("robot_arm_flexible_cable", 0, "ToolProbe", "position z", Stat::At(0.2), 0.600, Tol::Abs(1e-4), "4-DOF arm home dwell exact forward kinematics z = 0.600 m"),
    ex("robot_arm_flexible_cable", 0, "ToolProbe", "position x", Stat::Final, 0.641507, Tol::Abs(5e-4), "4-DOF arm target pose exact 3D forward kinematics x"),
    ex("robot_arm_flexible_cable", 0, "ToolProbe", "position y", Stat::Final, 0.641507, Tol::Abs(5e-4), "4-DOF arm target pose exact 3D forward kinematics y"),
    ex("robot_arm_flexible_cable", 0, "ToolProbe", "position z", Stat::Final, 0.578184, Tol::Abs(5e-4), "4-DOF arm target pose exact 3D forward kinematics z"),
    // --- 2-axis ballbot stabilized by decoupled CARE LQR (Nagarajan, Kantor & Hollis, IJRR 2014):
    // released from (pitch = 5.0 deg, roll = 3.5 deg), both body tilts settle within 0.15 deg and ball returns to origin.
    ex("robot_ballbot_lqr", 0, "Body", "orientation pitch (Y)", Stat::Final, 0.0, Tol::Abs(0.15), "LQR stabilizes ballbot body pitch back to upright (0 deg)"),
    ex("robot_ballbot_lqr", 0, "Body", "orientation roll (X)", Stat::Final, 0.0, Tol::Abs(0.15), "LQR stabilizes ballbot body roll back to upright (0 deg)"),
    ex("robot_ballbot_lqr", 0, "Ball", "position x", Stat::Final, 0.0, Tol::Abs(5e-3), "LQR returns ballbot sphere to x = 0"),
    ex("robot_ballbot_lqr", 0, "Ball", "position y", Stat::Final, 0.0, Tol::Abs(5e-3), "LQR returns ballbot sphere to y = 0"),
    // --- cart-pole stabilized by 100 Hz 1-tick-delayed inline MLP policy (Jacobian equals CARE LQR gain):
    // released from 8.0 deg tilt, pole settles upright (< 0.05 deg) and cart returns to origin (< 5 mm).
    ex("robot_cartpole_onnx_policy", 0, "Pole", "orientation pitch (Y)", Stat::Final, 0.0, Tol::Abs(0.05), "100 Hz delayed MLP policy stabilizes inverted pole to upright (0 deg)"),
    ex("robot_cartpole_onnx_policy", 0, "Cart", "position x", Stat::Final, 0.0, Tol::Abs(5e-3), "100 Hz delayed MLP policy returns cart to x = 0"),
    // --- parallel closed-loop bipedal leg with pushrod knee and ankle four-bar linkages:
    // peak squat (t = 1.0 s) achieves KneeJoint = -36.00 deg (-0.628319 rad), AnkleJoint = +18.00 deg (+0.314159 rad),
    // Pelvis z = 0.67042 m (2 mm covers SMC Hertz floor contact compliance), and pushrod loop closure < 1e-11 m.
    ex(
        "robot_closed_loop_biped_leg",
        0,
        "KneeJoint",
        "relative rotation z (joint frame)",
        Stat::At(1.0),
        -0.62831853,
        Tol::Abs(1e-3),
        "four-bar knee pushrod loop closure delivers exact -36.00 deg at peak squat",
    ),
    ex(
        "robot_closed_loop_biped_leg",
        0,
        "AnkleJoint",
        "relative rotation z (joint frame)",
        Stat::At(1.0),
        0.31415927,
        Tol::Abs(1e-3),
        "four-bar ankle pushrod loop closure delivers exact +18.00 deg at peak squat",
    ),
    ex("robot_closed_loop_biped_leg", 0, "Pelvis", "position z", Stat::At(1.0), 0.67042, Tol::Abs(2e-3), "pelvis heave z_hip = H_foot + 2 L cos(38 deg) = 0.6704 m at peak squat"),
    ex("robot_closed_loop_biped_leg", 0, "KneePushrod", "constraint violation", Stat::MaxAbs, 0.0, Tol::Abs(1e-11), "maximal-coordinate knee pushrod loop closure below 1e-11 m"),
    ex("robot_closed_loop_biped_leg", 0, "AnklePushrod", "constraint violation", Stat::MaxAbs, 0.0, Tol::Abs(1e-11), "maximal-coordinate ankle pushrod loop closure below 1e-11 m"),
    // --- four-finger NSC robotic hand grasping and lifting a 0.25 kg cylinder by +100 mm (z = 0.060 -> 0.160 m):
    // torque-capped Coulomb friction grasp holds the cylinder without slip during suspended dwell [1.3, 1.6] s.
    ex("robot_dexterous_hand_grasp", 0, "TargetCyl", "position z", Stat::Mean(1.3, 1.6), 0.160, Tol::Abs(3e-3), "4-finger NSC frictional grasp lifts cylinder CoM by +100 mm to z = 0.160 m"),
    // --- planar 2R hybrid force/motion polishing via sensor_contact + Khatib (1987) operational-space control:
    // normal contact regulates fz = 15.0 N, Coulomb sliding gives ft = mu F_z = 1.50 N over [0.8, 1.6] s,
    // and tangential motion tracks x_d up to 0.570 m within 5 mm dynamic lag.
    ex("robot_hybrid_force_polishing", 0, "PadForce", "fz", Stat::Mean(0.8, 1.6), 15.0, Tol::Rel(1e-2), "OSC hybrid force loop regulates normal polishing contact force to 15.0 N"),
    ex("robot_hybrid_force_polishing", 0, "PadForce", "ft", Stat::Mean(0.8, 1.6), 0.10 * 15.0, Tol::Rel(2e-2), "Coulomb sliding friction ft = mu F_z = 1.50 N during forward polishing stroke"),
    ex("robot_hybrid_force_polishing", 0, "TcpProbe", "position x", Stat::Max, 0.570, Tol::Abs(5e-3), "OSC motion axis sweeps pad to x_max = 0.570 m within 5 mm"),
    // --- 3R arm supervised by 7-state ctl_state_machine + live ctl_ik stacking PickCube onto BaseCube at (0.52, 0, 0.025) m:
    // IK residual < 1e-6 m at every step; 50 mm PickCube settles squarely on top at x = 0.520 m, z = 0.075 m.
    ex("robot_ik_cube_stacking", 0, "IK", "pos_err", Stat::Max, 0.0, Tol::Abs(1e-6), "live ctl_ik residual < 1e-6 m across the 7-state stacking cycle"),
    ex("robot_ik_cube_stacking", 0, "PickCube", "position x", Stat::Final, 0.520, Tol::Abs(2e-3), "PickCube stacked centred over BaseCube at x = 0.520 m"),
    ex("robot_ik_cube_stacking", 0, "PickCube", "position z", Stat::Final, 0.075, Tol::Abs(2e-3), "PickCube resting on 50 mm BaseCube at CoM height z = 0.050 + 0.025 = 0.075 m"),
    // --- 4-wheel X-pattern mecanum robot (r = 0.08 m, l_x = l_y = 0.20 m, w_nom = 7.5 rad/s, Lynch & Park Eq. 13.10):
    // Phase 1 forward v_x = r w = 0.600 m/s (dx = 0.570 m), Phase 2 strafe v_y = 0.600 m/s (dy = 0.570 m),
    // Phase 3 yaw spin psi' = r w / (l_x + l_y) = 1.500 rad/s (dpsi = 1.425 rad = 81.646 deg).
    ex("robot_mecanum_omniwheel", 0, "Chassis", "velocity x", Stat::At(0.7), 0.600, Tol::Rel(1e-2), "mecanum Phase 1 forward cruise v_x = r w_nom = 0.600 m/s"),
    ex("robot_mecanum_omniwheel", 0, "Chassis", "velocity y", Stat::At(1.9), 0.600, Tol::Rel(1e-2), "mecanum Phase 2 lateral strafe cruise v_y = r w_nom = 0.600 m/s"),
    ex("robot_mecanum_omniwheel", 0, "Chassis", "angular velocity z", Stat::Mean(2.8, 3.3), 1.500, Tol::Rel(1e-2), "mecanum Phase 3 zero-radius yaw rate r w_nom / (l_x + l_y) = 1.500 rad/s"),
    ex("robot_mecanum_omniwheel", 0, "Chassis", "position x", Stat::Final, 0.570, Tol::Abs(3e-3), "mecanum integrated forward displacement 0.95 * 0.600 = 0.570 m"),
    ex("robot_mecanum_omniwheel", 0, "Chassis", "position y", Stat::Final, 0.570, Tol::Abs(3e-3), "mecanum integrated lateral strafe displacement 0.95 * 0.600 = 0.570 m"),
    ex("robot_mecanum_omniwheel", 0, "Chassis", "orientation yaw (Z)", Stat::Final, 81.64648, Tol::Abs(0.5), "mecanum integrated yaw rotation 0.95 * 1.500 rad = 81.65 deg"),
    // --- 12-DOF quadruped robots (total mass 10.60 kg -> weight W = 103.986 N) in diagonal trot:
    // time-averaged vertical ground reaction balances total robot weight -W (2 % covers finite gait-cycle windowing).
    ex(
        "robot_quadruped_onnx_policy",
        0,
        "Floor",
        "contact force z",
        Stat::Mean(0.2, 2.4),
        -10.60 * 9.81,
        Tol::Rel(2e-2),
        "mean vertical floor reaction balances 10.60 kg quadruped weight -m g = -103.99 N",
    ),
    ex("robot_quadruped_trot", 0, "Floor", "contact force z", Stat::Mean(0.2, 2.4), -10.60 * 9.81, Tol::Rel(2e-2), "mean vertical floor reaction balances 10.60 kg quadruped weight -m g = -103.99 N"),
    // --- 8-DOF quadruped (4.00 kg, W = 39.24 N) stepping on a 3D Drucker-Prager MPM sand bed (66.3552 kg):
    // exact granular mass invariance; summed vertical foot forces balance robot weight (5 % covers dynamic stepping impulse).
    ex("robot_quadruped_soft_soil", 0, "SandBed", "total_mass", Stat::Final, 66.3552, Tol::Rel(1e-5), "MPM granular sand bed exact mass conservation (4608 particles)"),
    ex(
        "robot_quadruped_soft_soil",
        0,
        "SandBed",
        "total vertical foot support",
        Stat::SumChannels(
            &[
                ("SandBed", "FL_Foot force z"),
                ("SandBed", "FR_Foot force z"),
                ("SandBed", "RL_Foot force z"),
                ("SandBed", "RR_Foot force z"),
            ],
            &Stat::Mean(0.2, 1.8),
        ),
        4.00 * 9.81,
        Tol::Rel(5e-2),
        "time-averaged MPM sand support across 4 feet balances 4.00 kg quadruped weight",
    ),
    // --- SCARA pick-and-place robot (1.2 kg quill + 1.0 kg gripper/part = 2.2 kg -> weight 21.582 N):
    // quill holds exact weight 21.582 N at dwells; Gripper hits exact pick (0.33, 0.18, 0.03), place (0.33, -0.18, 0.03), home (0.30, 0).
    ex("robot_scara", 0, "Z", "force", Stat::At(0.1), 2.2 * 9.81, Tol::Rel(1e-3), "SCARA quill holds vertical weight (m_quill + m_gripper) g = 21.582 N at home dwell"),
    ex("robot_scara", 0, "Z", "force", Stat::Final, 2.2 * 9.81, Tol::Rel(1e-3), "SCARA quill holds vertical weight 21.582 N at final dwell"),
    ex("robot_scara", 0, "Gripper", "position x", Stat::At(1.3), 0.33, Tol::Abs(1e-4), "SCARA gripper reaches pick point x = 0.33 m"),
    ex("robot_scara", 0, "Gripper", "position y", Stat::At(1.3), 0.18, Tol::Abs(1e-4), "SCARA gripper reaches pick point y = 0.18 m"),
    ex("robot_scara", 0, "Gripper", "position z", Stat::At(1.3), 0.03, Tol::Abs(1e-4), "SCARA gripper reaches pick height z = 0.03 m"),
    ex("robot_scara", 0, "Gripper", "position x", Stat::At(2.9), 0.33, Tol::Abs(1e-4), "SCARA gripper reaches place point x = 0.33 m"),
    ex("robot_scara", 0, "Gripper", "position y", Stat::At(2.9), -0.18, Tol::Abs(1e-4), "SCARA gripper reaches place point y = -0.18 m"),
    ex("robot_scara", 0, "Gripper", "position x", Stat::Final, 0.30, Tol::Abs(1e-4), "SCARA gripper returns to home x = 0.30 m"),
    ex("robot_scara", 0, "Gripper", "position y", Stat::Final, 0.0, Tol::Abs(1e-4), "SCARA gripper returns to home y = 0.00 m"),
    // --- antagonistic tendon-driven arm (M = 1.50 kg, x_cm = 0.244 m, R = 0.05 m, k = 20 kN/m) + mimic gripper:
    // static torque balance R k (p_flex - p_ext - 2 R theta) = M g x_cm cos(theta) gives theta_eq = 0.50864 rad,
    // T_flex = 131.36 N, T_ext = 68.64 N (2..2.5 % on tensions reflects 0.07 mm wrap-tangent sensitivity);
    // bilateral mimic closes slave jaw to +0.025 m with symmetry error < 0.1 mm.
    ex(
        "robot_tendon_driven_arm",
        0,
        "ElbowJoint",
        "relative rotation z (joint frame)",
        Stat::Final,
        0.508641,
        Tol::Rel(5e-3),
        "antagonistic tendon-gravity static equilibrium angle theta_eq = 0.50864 rad",
    ),
    ex("robot_tendon_driven_arm", 0, "FlexorTendon", "tension_end", Stat::Final, 131.359, Tol::Rel(2e-2), "antagonistic flexor co-contraction equilibrium tension 131.36 N"),
    ex("robot_tendon_driven_arm", 0, "ExtensorTendon", "tension_end", Stat::Final, 68.641, Tol::Rel(2.5e-2), "antagonistic extensor co-contraction equilibrium tension 68.64 N"),
    ex("robot_tendon_driven_arm", 0, "GripperMimic", "error", Stat::MaxAbs, 0.0, Tol::Abs(1e-4), "bilateral mimic gripper symmetry error |q_slave + q_master| < 0.1 mm"),
    ex("robot_tendon_driven_arm", 0, "GripperMimic", "slave_coord", Stat::Final, 0.025, Tol::Abs(1e-4), "bilateral mimic slave jaw closes to +25.0 mm opposing -25.0 mm master"),
    // --- planar 2R arm held by Khatib operational-space gravity compensation (m1 = 3 kg, l1 = 0.5 m at -25 deg; m2 = 2 kg, l2 = 0.4 m at 45 deg):
    // exact holding torques tau_1 = -18.3337 N m, tau_2 = -2.7747 N m with zero joint drift.
    ex(
        "robot_two_link_osc_gravity_hold",
        0,
        "Shoulder",
        "torque",
        Stat::Mean(0.5, 2.0),
        -18.333726,
        Tol::Rel(1e-3),
        "exact 2R static shoulder gravity compensation torque -g [m1 l1/2 cos(-25) + m2 (l1 cos(-25) + l2/2 cos(45))]",
    ),
    ex("robot_two_link_osc_gravity_hold", 0, "Elbow", "torque", Stat::Mean(0.5, 2.0), -2.774687, Tol::Rel(1e-3), "exact 2R static elbow gravity compensation torque -g m2 (l2 / 2) cos(45)"),
    ex("robot_two_link_osc_gravity_hold", 0, "Shoulder", "angle", Stat::MaxAbs, 0.0, Tol::Abs(1e-6), "OSC model-based gravity hold maintains zero shoulder drift"),
    ex("robot_two_link_osc_gravity_hold", 0, "Elbow", "angle", Stat::MaxAbs, 0.0, Tol::Abs(1e-6), "OSC model-based gravity hold maintains zero elbow drift"),
];
