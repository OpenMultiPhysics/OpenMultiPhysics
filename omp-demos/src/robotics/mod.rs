//! Manipulators, legged robots, grippers, IK, and neural-policy control example models.

crate::demo_group! {
    robot_two_link_pd: "3D", "Robotics", "Two-link arm - PD control with gravity compensation", "";
    robot_scara: "3D", "Robotics", "SCARA robot pick and place", "";
    robot_arm6_pick_place: "0D+3D", "Robotics", "Six-axis robot pick and place (PMSM joint drives)", "", Flagship;
    robot_delta: "3D", "Robotics", "Delta robot pick and place (parallelogram forearms)", "";
    robot_diff_drive: "0D+3D", "Robotics", "Differential-drive robot - PMSM wheel drives", "";
    robot_cartpole_lqr: "0D+3D", "Robotics", "Cart-pole stabilization - LQR state-space feedback", "";
    robot_quadruped_trot: "3D", "Robotics", "Quadruped robot - 12-DOF diagonal trot gait", "", Advanced;
    robot_closed_loop_biped_leg: "3D", "Robotics", "Parallel closed-loop bipedal leg - pushrod knee and ankle linkages", "", Advanced;
    robot_dexterous_hand_grasp: "3D", "Robotics", "Four-finger dexterous hand - NSC frictional grasp and lift", "", Advanced;
    robot_arm_flexible_cable: "1D+3D", "Robotics", "Four-axis robot arm with flexible ANCF cable harness", "", Advanced;
    robot_ik_pose_tracking: "0D+3D", "Robotics", "Planar 2R arm - live IK circular TCP tracking", "";
    robot_hybrid_force_polishing: "0D+3D", "Robotics", "Planar 2R arm - hybrid force/motion polishing (OSC)", "", Advanced;
    robot_tendon_driven_arm: "3D", "Robotics", "Tendon-driven arm with mimic-joint parallel gripper", "";
    robot_cartpole_onnx_policy: "0D+3D", "Robotics", "Cart-pole stabilization - ONNX neural policy (100 Hz, 1-tick delay)", "";
    cad_urdf_robot_import: "3D", "Robotics", "URDF 3-DOF articulated robot arm import", "";
    mimic_parallel_gripper: "3D", "Robotics", "Parallel-jaw gripper with bilateral mimic joint - grasp and lift (NSC)", "";
    robot_mecanum_omniwheel: "0D+3D", "Robotics", "Mecanum omnidirectional robot - forward, strafe and yaw spin", "";
    robot_humanoid_balance: "0D+3D", "Robotics", "Humanoid biped balance - IMU state-space push recovery", "", Advanced;
    robot_ballbot_lqr: "0D+3D", "Robotics", "Ballbot 2-axis balancing - LQR state-space & IMU feedback", "";
    robot_6dof_arm_trajectory: "3D", "Robotics", "Six-DOF manipulator arm - smooth trajectory & FK/torque check", "";
    robot_quadruped_onnx_policy: "0D+3D", "Robotics", "Quadruped robot - 12-DOF ONNX neural policy (100 Hz, 1-tick delay)", "", Advanced;
    robot_quadruped_soft_soil: "3D", "Robotics", "Quadruped robot standing and stepping on MPM granular sand", "", Advanced;
    robot_7dof_pick_place: "0D+3D", "Robotics", "Seven-axis redundant arm - live IK pick and lift", "", Advanced;
    robot_ik_cube_stacking: "0D+3D", "Robotics", "Articulated arm - FSM + live IK cube stacking (SMC)", "", Advanced;
    robot_diff_ik_circle: "0D+3D", "Robotics", "Redundant 3R arm - differential IK circular tracking", "";
    robot_joint_impedance_cases: "3D", "Robotics", "Two-link arm - joint impedance control (3 cases)", "";
    tendon_3d_continuum_mast: "3D", "Robotics", "3D continuum mast - three-tendon antagonistic steering", "";
    humanoid_leg_actuator_codesign: "0D+3D", "Robotics", "Humanoid leg squat with payload - knee reduction, FOC PMSM drives and motor heating", "", Flagship;
    pneumatic_soft_gripper_bending: "2D", "Robotics", "Pneumatic soft gripper finger - coupled ideal-gas cavity and Neo-Hookean bending", "";
    robot_two_link_osc_gravity_hold: "3D", "Robotics", "Planar 2R arm held by an operational-space controller - gravity compensation without drift", "", Advanced;
}
