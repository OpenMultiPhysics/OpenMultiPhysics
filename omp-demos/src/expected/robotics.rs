//! Expected values of the robot examples (topic "Robotics").
use super::*;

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
    ex("robot_diff_drive", 0, "Chassis", "orientation yaw (Z)", Stat::Final, 4.50 * 180.0 / 3.141592653589793 - 360.0, Tol::Abs(2.0), "final heading 4.50 rad = 257.8 deg, reported wrapped to (-180, 180]"),
];
