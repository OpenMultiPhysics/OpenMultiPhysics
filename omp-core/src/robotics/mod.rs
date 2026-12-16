//! Clean-room pure-Rust rigid-body dynamics, inverse kinematics, and operational-space control
//! for articulated serial manipulator chains (up to [`MAX_DOF`] = 8 DOF).
//!
//! Grounded strictly in open peer-reviewed literature:
//! * Featherstone, R. (2008). *Rigid Body Dynamics Algorithms*. Springer — 6D spatial Plücker
//!   algebra, Recursive Newton–Euler Algorithm (RNEA), Composite Rigid Body Algorithm (CRBA),
//!   and Articulated Body Algorithm (ABA).
//! * Carpentier, J., & Mansard, N. (2018). *Analytical Derivatives of Rigid Body Dynamics
//!   Algorithms*. Robotics: Science and Systems (RSS) — analytical sensitivities
//!   $\partial\tau/\partial q$, $\partial\tau/\partial\dot{q}$, and forward-dynamics derivatives.
//! * Khatib, O. (1987). *A Unified Approach for Motion and Force Control of Robot Manipulators:
//!   The Operational Space Formulation*. IEEE J. Robotics and Automation, 3(1), 43–53 —
//!   dynamically consistent task-space inertia decoupling $\Lambda = (J M^{-1} J^T)^{-1}$,
//!   hybrid motion/force selection, and null-space projection.
//!
//! All quantities use SI units: lengths in meters [m], angles in radians [rad], masses in [kg],
//! inertias in [kg·m²], forces in [N], torques in [N·m], and velocities in [m/s] / [rad/s].

pub mod featherstone;
pub mod ik;
pub mod import_robot;
pub mod localize;
pub mod osc;
pub mod trajopt;

pub use featherstone::{
    AbaDerivatives, FkState, JointSpec, JointType, MAX_DOF, RneaDerivatives, SerialChain, TaskJacobian, crf, crm,
    euler_xyz_to_rot, rodrigues, rot_to_euler_xyz, rotvec_to_rot, skew, so3_log, spatial_inertia,
    spatial_xform_inv_motion, spatial_xform_motion,
};
pub use ik::{DiffIkConfig, IkConfig, IkResult, solve_diff_ik, solve_ik};
pub use import_robot::{
    RobotControllerKind, RobotFormat, RobotImportOptions, RobotImportReport, detect_robot_format,
    import_robot_from_path, import_robot_from_str,
};
pub use localize::{channel_notes, defs, specific_help};
pub use osc::{OscConfig, OscOutput, OscState, OscTarget, compute_osc_torque};
pub use trajopt::{
    CollocationConfig, CollocationResult, IlqrConfig, IlqrResult, Rk4StepSens, hermite_simpson_defects, rk4_step,
    rk4_step_and_sens, solve_direct_collocation, solve_ilqr,
};
