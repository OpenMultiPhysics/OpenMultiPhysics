//! Example models: one file per example, registered in [`demos`]. Most are interfaces of the
//! Project Chrono demo programs (named in `Demo::chrono`) built from library components.

use omp_core::fe::ElemShape;
use omp_core::geom::{BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, MeshSpec, ParamNum, v2_num, v3_num};
use omp_core::model::{FnSpec, Note, Project, Value};

/// How demanding an example is to follow: component count, physics coupling and study type.
/// Entries of the registry that carry no tag are [`Complexity::Intermediate`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Complexity {
    /// one concept, few components, usually an analytic check
    Simple,
    /// a realistic single-domain model or a small coupling
    Intermediate,
    /// coupled multiphysics, control, uncertainty / optimization studies or large models
    Advanced,
    /// flagship-level multiphysics showcases for demonstrations and presentations
    Flagship,
}

impl Complexity {
    pub const ALL: [Complexity; 4] = [Complexity::Simple, Complexity::Intermediate, Complexity::Advanced, Complexity::Flagship];
    pub fn name(self) -> &'static str {
        match self {
            Complexity::Simple => "Simple",
            Complexity::Intermediate => "Intermediate",
            Complexity::Advanced => "Advanced",
            Complexity::Flagship => "Flagship",
        }
    }
}

pub struct Demo {
    /// stable identifier (file name)
    pub id: &'static str,
    /// dimensions of the model, "0D", "3D", "0D+3D", ...
    pub dim: &'static str,
    pub topic: &'static str,
    pub name: &'static str,
    /// Project Chrono demo the example is based on ("" if none)
    pub chrono: &'static str,
    pub complexity: Complexity,
    pub build: fn() -> Project,
}

impl Demo {
    /// Whether the model has a `0D` / `1D` / `2D` / `3D` part (`dim` lists them joined by "+").
    pub fn has_dim(&self, d: &str) -> bool {
        self.dim.split('+').any(|x| x.trim() == d)
    }
}

macro_rules! demo_mod {
    ($m:ident) => {
        mod $m;
    };
    ($p:ident $m:ident) => {};
}

macro_rules! complexity_tag {
    () => {
        Complexity::Intermediate
    };
    ($c:ident) => {
        Complexity::$c
    };
}

macro_rules! demos {
    ($($(@ $p:ident ::)? $m:ident : $dim:literal, $topic:literal, $name:literal, $chrono:literal $(, $cx:ident)?;)*) => {
        $(demo_mod!($($p)? $m);)*
        /// Raw (un-arranged) builders in registry order, stored in static read-only memory so
        /// metadata queries skip model-map layout (`layout::arrange_demo`) and stack-heavy Vec
        /// construction.
        const RAW_DEMOS: &[(&'static str, fn() -> Project)] = &[
            $((stringify!($m), $($p::)? $m::build)),*
        ];
        /// All example models, in library order.
        pub fn demos() -> Vec<Demo> {
            vec![$(Demo { id: stringify!($m), dim: $dim, topic: $topic, name: $name, chrono: $chrono, complexity: complexity_tag!($($cx)?), build: {
                fn arranged() -> Project {
                    layout::arrange_demo(stringify!($m), $($p::)? $m::build())
                }
                arranged
            } }),*]
        }
    };
}

/// Acoustics (WBM) examples and their helpers.
pub mod wbm;
/// Tidy model-map layout of the examples.
pub mod layout;
/// Flow layout engine of the example maps (lanes, sizes, line routing).
// model-map layout, in the library root because the result viewers use it too
pub use omp_core::layout_flow;
/// Hand-tuned layouts of a few examples.
pub mod layout_hand;
/// Building blocks of the ECU-controlled engine examples.
pub mod engine_kit;
/// Building blocks of the reduced-order-model examples (plane wall RC ladder and its ROM).
pub mod rom_kit;
/// Expected values of example results (analytic or published), checked by one generic test.
pub mod expected;

demos! {
    vehicle_launch: "0D", "Power-train", "Vehicle launch - engine, clutch, gearbox", "demo_CH_powertrain";
    torsional_modal: "0D", "Power-train", "Torsional vibration of a shaft line (modal)", "";
    planetary: "0D", "Power-train", "Planetary gear set with brake", "", Simple;
    shaft_gearbox: "0D+3D", "Power-train", "Gearbox reaction on a 3D housing", "demo_CH_powertrain";
    driveline_bevel_motors: "0D+3D", "Power-train", "Driveline motors - bevel gearbox to a flywheel, shaft to a carriage", "";
    freewheel: "0D", "Power-train", "Freewheel (one-way clutch)", "", Simple;
    torque_converter_launch: "0D", "Power-train", "Torque converter with a one-way stator clutch", "";
    elastic_gear: "0D", "Power-train", "Elastic gear pair with compliant teeth", "";
    hydraulic_crane: "0D+3D", "Mechanisms", "Hydraulic crane (ChHydraulicActuator2)", "demo_MBS_hydraulic_crane", Advanced;
    hydraulic_actuator: "0D+3D", "Mechanisms", "Hydraulic actuator lifting a mass", "demo_MBS_hydraulic_actuator";
    shaft_to_body: "0D+3D", "Power-train", "Motor to shaft line to flywheel on a 3D hinge", "";
    cantilever_modal: "1D", "Modal", "Cantilever beam modes (Chrono Modal)", "demo_MOD_analysis", Simple;
    modal_hanging_beam: "1D", "Modal", "Hanging beam - pre-stressed modes with damping", "";
    modal_reduction: "1D", "Modal", "Craig-Bampton reduced beam (ChModalAssembly)", "demo_MOD_reduction";
    modal_herting_vs_full: "1D", "Modal", "Cantilever beams - full model and Herting reduction", "";
    modal_herting_shell_vs_full: "2D", "Modal", "Clamped plates - full shell model and Herting reduction", "";
    slewing_beam: "1D", "Modal", "Slewing flexible beam with modal reduction", "demo_MOD_slewing_beam";
    beam_pendulum: "1D", "FEA beams", "Flexible beam pendulum", "", Simple;
    beams_euler: "1D", "FEA beams", "Euler beams - L-frame under a tip load", "demo_FEA_beamsEuler", Simple;
    beams_iga: "1D", "FEA beams", "IGA Cosserat rod - curved beam", "demo_FEA_beamsIGA";
    rod_cosserat_twist: "1D+3D", "FEA beams", "IGA Cosserat rod - Saint-Venant torsion", "", Simple;
    rod_michell_buckling: "1D+3D", "FEA beams", "Tensioned IGA Cosserat rod - Michell helical buckling", "", Advanced;
    snap_fit_latch_insertion: "1D+3D", "FEA beams", "Snap-fit cantilever latch insertion (FEA NSC contact, ADMM)", "";
    beam_sleeve_propped: "1D", "FEA beams", "Beam sleeve - cantilever propped by a sliding outlet", "";
    beams_ancf: "1D", "FEA beams", "ANCF 3333 and 3243 beams", "demo_FEA_beamsANCF";
    beams_static: "1D", "FEA beams", "Timoshenko cantilever - static deflection", "demo_FEA_beams_static", Simple;
    mc_beam_stress_reliability: "1D", "FEA beams", "Cantilever beam reliability - FEA Monte Carlo and Sobol indices", "", Advanced;
    rel_cantilever_form_sorm: "1D", "FEA beams", "Cantilever reliability - FORM / SORM / ISPUD", "", Advanced;
    rf_cantilever_random_modulus: "1D", "FEA beams", "Cantilever with a random Young's modulus field (KL expansion)", "", Advanced;
    beams_rotor: "1D", "FEA beams", "Rotating Timoshenko blade (rotor)", "demo_FEA_beams_rotor";
    cable_mass: "1D", "FEA beams", "Hanging cable with a mass", "demo_FEA_cables", Simple;
    cables_sparse_direct: "1D", "FEA beams", "Hanging cable with Pardiso MKL or Apple Accelerate", "demo_FEA_cablesMKL";
    ancf_slope_clamp: "1D", "FEA beams", "ANCF cables - clamped (slope) versus pinned", "demo_FEA_beams_constr";
    ancf_slope_clamp_inclined_cases: "1D", "FEA beams", "ANCF cable clamped at an inclined slope (slope clamp, absolute direction)", "", Simple;
    cable_y_junction_ancf: "1D+3D", "FEA beams", "Branched Y-junction ANCF cable network - catenary equilibrium", "";
    helix_spring: "1D", "FEA beams", "Helical spring of Euler beams", "", Simple;
    truss: "1D", "FEA beams", "Truss bridge of bar elements", "demo_FEA_truss", Simple;
    spring_chain: "1D", "FEA beams", "Chain of ChElementSpring elements", "", Simple;
    fea_buckling_column: "1D", "FEA beams", "Euler column buckling (linear buckling)", "", Simple;
    fea_snap_through_truss: "1D", "FEA beams", "Snap-through of a shallow truss (arc-length)", "", Simple;
    plate_modal: "2D", "FEA shells", "Clamped plate vibration modes", "", Simple;
    harmonic_plate: "2D", "Frequency response", "Harmonic response of a clamped plate", "";
    plate_pressure: "2D", "FEA shells", "Plate under pressure pulse", "";
    shells_reissner: "2D", "FEA shells", "Reissner shell with a hole under load", "demo_FEA_shellsReissner";
    fea_laminate_strip: "2D", "FEA shells", "Carbon/epoxy laminate strip (CLT check)", "";
    fe_shell_orthotropic_strip_cases: "2D", "FEA shells", "Orthotropic shell strip - fibre along and across the span (cases)", "", Simple;
    shells_bst: "2D", "FEA shells", "BST thin shell drape", "demo_FEA_shellsBST";
    cloth_twist_shell: "2D+3D", "FEA shells", "Twisted thin elastic shell strip - wrinkling and buckling onset", "";
    shells_ancf: "2D", "FEA shells", "ANCF 3423 shell cantilever", "demo_FEA_shellsANCF_3423_3443";
    shells_ancf_3833: "2D", "FEA shells", "ANCF 3833 (8-node) shell cantilever", "demo_FEA_shellsANCF_3833";
    shells_ancf_3443_static: "2D", "FEA shells", "ANCF 3443 shell strip - static tip load", "demo_FEA_shellsANCF_3423_3443";
    slider_crank: "3D", "Mechanisms", "Slider-crank mechanism", "demo_MBS_crank", Simple;
    pendulum: "3D", "Mechanisms", "Simple pendulum", "demo_MBS_pendulum", Simple;
    double_pendulum: "3D", "Mechanisms", "Double pendulum", "", Simple;
    dzhanibekov_effect: "3D", "Mechanisms", "Dzhanibekov effect - intermediate-axis instability of a free T-handle", "", Simple;
    tendon_capstan_benchmark: "3D", "Mechanisms", "Capstan Atwood machine - Euler-Eytelwein tendon benchmark", "", Simple;
    tendon_atwood_pinhole: "3D", "Mechanisms", "Atwood machine - pinhole-routed spatial tendon", "", Simple;
    tendon_block_and_tackle: "3D", "Mechanisms", "Block and tackle - 2:1 multi-roller spatial tendon hoist", "", Simple;
    fourbar: "3D", "Mechanisms", "Four-bar linkage", "demo_MBS_fourbar", Simple;
    gears: "3D", "Mechanisms", "Gear train and belt pulley", "demo_MBS_gears", Simple;
    motors: "3D", "Mechanisms", "Rotary and linear motors", "demo_MBS_motors", Simple;
    motor_guides_cases: "3D", "Mechanisms", "Motor guides - revolute, cylindrical and free (cases)", "", Simple;
    ctl_cruise_control: "3D", "Control systems", "Cruise control - PID speed hold on a slope through a linear actuator", "";
    rev_limits: "3D", "Joints", "Revolute joint with limits", "demo_MBS_rev_limits", Simple;
    mbs_joint_zoo: "3D", "Joints", "3D joint gallery - revolute, prismatic, spherical, universal, lock, bushing and distance", "", Simple;
    prismatic_limits: "3D", "Joints", "Prismatic joint with limits", "demo_MBS_prismatic_limits", Simple;
    ujoint: "3D", "Joints", "Universal joint drive shaft", "demo_MBS_ujoint", Simple;
    rev_sph: "3D", "Joints", "Revolute-spherical composite joint", "demo_MBS_rev_sph", Simple;
    joints_lock_family: "3D", "Joints", "Lock joints - point-line, point-plane, Oldham, parallel, distance, revolute-prismatic", "";
    joints_pendulum_screw_spline: "3D", "Joints", "Added inertia, orthogonal link, spline guide and screw", "";
    rev_trans: "3D", "Joints", "Revolute-translational composite joint", "demo_MBS_rev_trans", Simple;
    planar: "3D", "Joints", "Planar joint", "demo_MBS_planar", Simple;
    clearance_pin_apgd: "3D", "Joints", "Clearance joint - pin dropping in a loose hole (NSC, APGD)", "", Simple;
    link_bushing: "3D", "Joints", "Bushings versus kinematic joints", "demo_MBS_link_bushing", Simple;
    bushing_plastic_mate: "3D", "Joints", "Bushing stopping a block - plastic and mate types (cases)", "", Simple;
    spring: "3D", "Springs", "Linear and nonlinear spring-dampers", "demo_MBS_spring", Simple;
    rot_spring: "3D", "Springs", "Rotational spring-damper", "demo_MBS_rot_spring", Simple;
    spring_mass_cases: "3D", "Springs", "Spring-mass oscillator (3 cases)", "", Simple;
    sens_imu_gps_spring_mass: "3D", "Springs", "Spring-mass oscillator read by an IMU and a GPS receiver", "demo_SEN_GPSIMU", Simple;
    sens_radar_target: "3D", "Springs", "Radar tracking a receding box", "demo_SEN_radar", Simple;
    sens_depth_camera_lidar_ranges: "3D", "Springs", "Depth camera and wide-fan lidar ranges", "", Simple;
    sens_lidar_camera_wall_ranges: "3D", "Springs", "Lidar and camera looking at a wall", "";
    mbs_leapfrog_oscillator: "3D", "Springs", "Leapfrog explicit oscillator - symplectic energy conservation", "", Simple;
    oscillator_semi_implicit: "3D", "Springs", "Semi-implicit Euler oscillator - bounded energy error", "", Simple;
    forced_oscillator_periodic: "3D", "Springs", "Driven oscillator - steady-state amplitude with automatic stop", "", Simple;
    cad_solidcraft_parametric_pendulum: "3D", "Mechanisms", "Parametric CAD pendulum - B-rep CAD to Chrono", "", Advanced;
    opt_spring_mass_tuning: "3D", "Springs", "Spring-mass tuning - natural frequency and critical damping", "", Advanced;
    vibration_absorber: "3D", "Frequency response", "Tuned vibration absorber (frequency response)", "";
    suspension: "3D", "Springs", "Quarter-car suspension over a bump", "demo_MBS_suspension";
    pinn_suspension_mc_uq: "3D", "Springs", "Quarter-car suspension ride UQ with a PINN surrogate", "", Advanced;
    mc_suspension_ride_uq: "3D", "Springs", "Quarter-car suspension ride UQ - correlated Monte Carlo and PCE surrogate", "", Advanced;
    imposed_motion: "3D", "Mechanisms", "Imposed motion from a CSV-like table", "demo_MBS_imposed_motion", Simple;
    earthquake: "3D", "Mechanisms", "Earthquake shaking of a frame", "demo_MBS_earthquake";
    bearing_ball_rotor: "3D", "Mechanisms", "Rotor in deep groove ball bearings (Hertz load zone)", "";
    bearing_journal_rotor: "3D", "Mechanisms", "Rotor in short journal bearings (Ocvirk)", "";
    bearing_types_cases: "3D", "Mechanisms", "Rolling bearing types - ball, angular contact, roller, tapered (cases)", "";
    bearing_journal_finite: "3D", "Mechanisms", "Rotor in finite-length journal bearings (Reynolds finite differences)", "";
    opt_solenoid_force_mass: "0D+3D", "Mechanisms", "Solenoid actuator optimization - net plunger force versus mass", "", Advanced;
    bouncing_balls: "3D", "Contact", "Bouncing balls (SMC contact)", "demo_MBS_collisionSMC", Simple;
    newtons_cradle: "3D", "Contact", "Newton's cradle - five steel spheres (SMC Hertz contact)", "";
    domino_spiral_topple: "3D", "Contact", "Domino spiral topple - wave propagation on an Archimedean spiral (NSC, APGD)", "";
    opt_bouncing_ball_target: "3D", "Contact", "Bouncing ball launch velocity optimization - second-bounce target", "", Advanced;
    sensor_contact_force_plate: "3D", "Contact", "Contact force plate - drop, slide and static weight", "", Simple;
    sensor_camera_lidar_raw_capture: "3D", "Contact", "Perception mast - raw Color, Depth camera and LiDAR capture", "", Simple;
    conveyor_friction_force: "3D", "Contact", "Conveyor belt friction - Coulomb slip-to-stick transition and traction force", "", Simple;
    heightfield_bouncing_spheres: "3D", "Contact", "Heightfield terrain - bouncing and rolling sphere, capsule and cone (SMC Hertz)", "";
    hydroelastic_nut_bolt_thread: "3D", "Contact", "Hydroelastic nut-on-bolt thread rundown (ISO M20x3)", "";
    vbd_cloth_drape_contact: "3D", "Contact", "VBD cloth sheet drape over a rigid sphere (GPU)", "";
    cloth_bending_stiffness: "3D", "Contact", "VBD cloth cantilever bending stiffness sweep (Peirce drape, cases)", "";
    vbd_cable_piling_self_contact: "3D", "Contact", "VBD elastic cable piling with self-collision (GPU)", "";
    vbd_cable_bundle_friction: "3D", "Contact", "VBD elastic cable bundle pushed on a frictional floor (GPU)", "";
    vbd_soft_block_pinch_carry: "3D", "Contact", "VBD soft hyperelastic block pinch and vertical lift (GPU)", "";
    collision_nsc: "3D", "Contact", "Bouncing balls (NSC contact)", "demo_MBS_collisionNSC", Simple;
    contact_flores_drop: "3D", "Contact", "Drop and rebound - Flores contact model", "", Simple;
    contact_hooke_stiff: "3D", "Contact", "Drop and rebound - Hooke contact, stiff contact, Newmark", "";
    contact_plain_coulomb_incline: "3D", "Contact", "Block on a 30 degree incline - plain Coulomb friction", "", Simple;
    mc_friction_sliding_uq: "3D", "Contact", "Sliding block friction UQ - Monte Carlo stopping distance", "", Advanced;
    contact_motor_carriage: "3D", "Contact", "Linear speed motor and a block carried by friction", "", Simple;
    feeder: "3D", "Contact", "Vibratory feeder - parts hop along a shaken tray", "";
    feeder_virtual: "3D", "Contact", "Vibratory feeder (ChFeeder, NSC)", "demo_MBS_feeder";
    robot_two_link_pd: "3D", "Robotics", "Two-link arm - PD control with gravity compensation", "";
    robot_scara: "3D", "Robotics", "SCARA robot pick and place", "";
    robot_arm6_pick_place: "0D+3D", "Robotics", "Six-axis robot pick and place (PMSM joint drives)", "", Advanced;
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
    opt_robot_swingup_ilqr: "0D+3D", "Robotics", "2R articulated arm swing-up - Control-Limited iLQR (FF + PD)", "", Advanced;
    opt_quadruped_gait_trajopt: "0D+3D", "Robotics", "Quadruped leg gait - Hermite-Simpson direct collocation", "", Advanced;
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
    opt_quadrotor_waypoints: "0D+3D", "Robotics", "Quadrotor 3D waypoint tracking - PD gain optimization", "", Advanced;
    opt_spring_cage_crawler: "3D", "Robotics", "Tetrahedral spring-cage crawler - gait frequency and phase optimization", "", Advanced;
    bricks: "3D", "Contact", "Falling stack of bricks", "demo_MBS_bricks";
    friction: "3D", "Contact", "Rolling and sliding friction", "demo_MBS_friction", Simple;
    conveyor: "3D", "Contact", "Conveyor belt", "demo_MBS_conveyor";
    spinning_top: "3D", "Contact", "Spinning top", "demo_MBS_spinning_tops", Simple;
    particles_conveyor: "3D", "Contact", "Particle cloud poured on a sphere", "";
    granular_settling: "3D", "Contact", "Granular settling (Chrono Multicore)", "btest_MCORE_settling";
    lock_links: "3D", "Joints", "Brake, trajectory and actuator links (ChLinkLock)", "";
    joint_two_body_pairs: "3D", "Joints", "Lock joints between two bodies - free and locked degrees of freedom, reactions", "";
    traj_spline_carrier: "3D", "Joints", "Spline guides on moving carriers - bead on a wedge (point on spline) and driven follower (trajectory)", "";
    block_modal: "3D", "FEA solids", "Elastic block modes", "", Simple;
    fea_basic: "3D", "FEA solids", "Tetrahedral beam under a static load", "demo_FEA_basic", Simple;
    fea_dynamics: "3D", "FEA solids", "Solid hit by a force pulse (Tetra 10)", "demo_FEA_dynamics";
    csg_bracket: "3D", "FEA solids", "Bracket from boolean primitives, graded tet mesh", "";
    hexa_ancf: "3D", "FEA solids", "ANCF 3813 brick cantilever", "demo_FEA_hexaANCF_3813";
    hexa_ancf_3843_static: "3D", "FEA solids", "ANCF 3843 brick cantilever - static tip load", "";
    hexa20: "3D", "FEA solids", "Hexa 20 cantilever modes", "";
    hexa_ancf_plastic: "3D", "FEA solids", "Elastoplastic ANCF brick bar (J2, uniaxial pull)", "demo_FEA_hexaANCF_3813_9";
    fe_drucker_prager_triaxial: "3D", "FEA solids", "Soil sample in triaxial compression - Drucker-Prager cone matches against J2 (cases)", "";
    fe_drucker_prager_uniaxial_tension_cases: "3D", "FEA solids", "Soil sample in uniaxial tension - Drucker-Prager tension, shear and compression matches against J2 (cases)", "";
    fe_drucker_prager_cap_compaction: "3D", "FEA solids", "Soil sample in isotropic compression - Drucker-Prager cap hardening and plastic compaction (cases)", "";
    tied_blocks: "3D", "FEA solids", "Tied non-matching meshes (node-to-face)", "";
    fea_contacts: "3D", "FEA solids", "FEA contacts - soft block and cable (SMC)", "demo_FEA_contacts_SMC";
    fea_contacts_nsc: "3D", "FEA solids", "FEA contacts with NSC and ADMM", "demo_FEA_contacts_NSC";
    fea_contacts_node_segments: "3D", "FEA solids", "FEA contacts - node cloud on a solid, segments on a cable", "demo_FEA_contacts_SMC";
    fe_contact_shell_beam_surface_node_cases: "3D", "FEA solids", "Shell plate and beam dropped on the floor - surface-mesh and node-cloud contact (SMC, cases)", "";
    fea_j2_plastic_bar: "3D", "FEA solids", "J2 elastoplastic bar - load and unload (multiphysics)", "", Simple;
    fea_mooney_rivlin_bar: "3D", "FEA solids", "Mooney-Rivlin rubber strip in tension (multiphysics)", "", Simple;
    fea_bolt_pretension: "3D", "FEA solids", "Bolt pretension and joint diagram (RBE3 section)", "";
    fea_ogden_treloar: "3D", "FEA solids", "Ogden rubber strip - Treloar uniaxial (multiphysics)", "", Simple;
    fea_rbe3_cantilever: "3D", "FEA solids", "Cantilever loaded through an RBE3 coupling", "", Simple;
    fea_rbe2_rigid_pad: "3D", "FEA solids", "Rigid (RBE2) vs distributing (RBE3) coupling of a thin plate", "", Simple;
    fea_explicit_bar_lumping: "3D", "FEA solids", "Axial wave in a bar - explicit Leapfrog with diagonal mass lumping", "", Intermediate;
    fea_deck_import: "3D", "FEA solids", "Nastran deck import - cantilever with SPC and FORCE cards", "";
    thermo_bar: "3D", "Thermo-elastic", "Thermo-elastic bar heating (multiphysics)", "demo_FEA_multiphysics";
    thermal: "3D", "Heat transfer", "Heat conduction in a plate (Tetra 4_P)", "demo_FEA_thermal", Simple;
    th_fe_volumetric_heating_radiating_rod: "3D", "Heat transfer", "FE rod with volumetric heating and a radiating end", "";
    electrostatics: "3D", "Electrostatics", "Electrostatics between electrodes (Tetra 4_P)", "demo_FEA_electrostatics", Simple;
    fe_electrostatics_surface_charge_layered_dielectric: "3D", "Electrostatics", "Surface charge on a layered dielectric (Tetra 4_P electrostatics)", "";
    fe_l_bracket_electrostatics_amr: "3D", "Electrostatics", "L-bracket electrostatics - adaptive refinement at the re-entrant corner (r^(2/3) singularity)", "", Advanced;
    hyperelastic: "3D", "FEA solids", "Hyperelastic Neo-Hookean block", "", Simple;
    peri_elastic: "3D", "Peridynamics", "Peridynamic elastic slab hit by a sphere", "demo_PERI_elastic";
    peri_fracture: "3D", "Peridynamics", "Peridynamic fracture of a brittle slab", "demo_PERI_fracture";
    peri_implicit: "3D", "Peridynamics", "Bond-based implicit peridynamic slab with fracture", "demo_PERI_implicit";
    peri_materials_cases: "3D", "Peridynamics", "Peridynamic column in a tank - linear elastic, springs, breakable springs and liquid (cases)", "";
    hmmwv: "3D", "Vehicle", "HMMWV acceleration on rigid terrain", "demo_VEH_HMMWV";
    sedan_lane_change: "3D", "Vehicle", "Sedan double lane change (path follower)", "demo_VEH_paths";
    sedan_tire_models_cornering_cases: "3D", "Vehicle", "Sedan on a circle - TMeasy, TMsimple and Pacejka 02 tires (cases)", "";
    sedan_coastdown_brake_templates_cases: "3D", "Vehicle", "Sedan coast-down - Simple and Shafts brake templates with the brake released (cases)", "", Simple;
    scm_vehicle: "3D", "Vehicle", "HMMWV on SCM deformable soil", "demo_VEH_SCMTerrain_WheeledVehicle", Advanced;
    json_vehicle: "3D", "Vehicle", "Vehicle from JSON specification files", "demo_VEH_WheeledJSON";
    m113: "3D", "Vehicle", "M113 tracked vehicle", "demo_VEH_M113", Advanced;
    truck_payload: "3D", "Vehicle", "Truck with a payload on a spring mount", "";
    truck_engine_templates_cases: "3D", "Vehicle", "Truck acceleration - Simple map and Simple engine templates (cases)", "";
    gator_driveline_rwd_cases: "3D", "Vehicle", "Utility vehicle launch - rear-wheel-drive and simple drivelines (cases)", "";
    assembled_vehicle: "3D", "Vehicle", "Vehicle assembled from subsystem templates", "demo_VEH_WheeledJSON", Advanced;
    veh_chassis_payload: "3D", "Vehicle", "Payload on the chassis interface of a JSON vehicle - mount force and tire loads", "";
    veh_assembled_payload: "3D", "Vehicle", "Assembled vehicle with a payload on the chassis interface and a performance analysis", "";
    veh_tracked_payload: "3D", "Vehicle", "Payload welded to the chassis interface of the M113 tracked vehicle", "";
    nami_scooter: "3D", "Applications", "Electric scooter over a bump - steering column loads (Nami Burn-E)", "nami_stem (Nami-Simulator)", Flagship;
    app_wind_turbine: "0D", "Applications", "Wind turbine drivetrain with a grid-connected induction generator", "", Advanced;
    app_elevator_hoist: "0D+3D", "Applications", "Elevator hoist - PMSM drive lifting a car one floor", "", Advanced;
    app_washing_machine: "0D+3D", "Applications", "Washing machine spin cycle - unbalanced drum on a suspended tub", "", Advanced;
    ctl_wired_cascade_and_wireless: "0D", "Control systems", "Wired control cascade and wireless bus - gain-scheduled thermal regulation", "", Advanced;
    ctl_fmu_actuator_lag: "0D", "Control systems", "FMU actuator lag - imported FMU in the signal graph (analytic check)", "";
    ctl_wasm_pi_thermal: "0D", "Control systems", "WASM PI controller - sandboxed user code in the signal graph (analytic check)", "";
    ctl_smith_predictor_dead_time: "0D", "Control systems", "Smith predictor for a dead-time process - state-space plant, transport delay and a plain PI loop (cases)", "";
    ctl_thermostat_relay_state_machine: "0D", "Control systems", "Thermostat limit cycle - hysteresis relay, state machine and indexed signal select", "";
    ctl_filter_types_dq0_roundtrip: "0D", "Control systems", "Signal filter types at 50 Hz and Clarke-Park round trip (amplitude- and power-invariant)", "";
    ctl_lookup_tables_extrapolation_cases: "0D", "Control systems", "Lookup tables 1D / 2D / 3D - exact multilinear interpolation, clamp versus linear extrapolation (cases)", "";
    ctl_math_operator_reference: "0D", "Control systems", "Signal math operators - twelve algebraic and transcendental blocks (analytic reference values)", "";
    ctl_signal_combiners_switch_conditions_trapezoidal_state_space: "0D", "Control systems", "Signal combiners, switch conditions and state-space methods (control test bench)", "";
    el_rc_step: "0D", "Electrical circuits", "RC step response (analytic check)", "", Simple;
    ctl_grid_pll_lvrt_dq0: "0D", "Control systems", "Three-phase grid SRF-PLL and dq0 transform under LVRT voltage sag", "";
    ctl_signal_loop_shaft_speed: "0D", "Control systems", "Signal loop on a shaft - sensor, gain and actuator close a speed loop", "", Simple;
    ctl_signal_loop_rc_current: "0D", "Control systems", "Signal loop on a current source - sensor, gain and actuator regulate an RC node", "", Simple;
    ctl_pid_tendon_payout_length: "3D", "Control systems", "Tendon length control - a PID drives the winch payout of a spatial tendon", "", Intermediate;
    sens_imu_gyro_damping_loop: "3D", "Control systems", "IMU gyroscope damping loop - a sensor on a rotor closes a torque loop", "", Intermediate;
    sens_gps_position_hold_loop: "3D", "Control systems", "GPS position hold - the east offset of a GPS receiver sets a force", "", Intermediate;
    sens_contact_force_regulation: "3D", "Control systems", "Contact force regulation - a force sensor and an integrator set a pushing force", "", Intermediate;
    subassembly_rc_bank: "0D", "Electrical circuits", "Subassemblies - bank of three RC branches (analytic check)", "", Simple;
    el_rlc_step: "0D", "Electrical circuits", "RLC step response (underdamped)", "", Simple;
    el_rlc_ac: "0D", "Electrical circuits", "RLC filter - AC sweep (Bode, impedance)", "", Simple;
    pinn_rlc_filter_opt: "0D", "Electrical circuits", "RLC low-pass filter tuning with a PINN surrogate", "", Advanced;
    el_buck: "0D", "Electrical circuits", "Buck converter with MOSFET and diode losses", "", Simple;
    el_boost: "0D", "Electrical circuits", "Boost converter", "", Simple;
    el_inverter_rl: "0D", "Electrical circuits", "Three-phase inverter with RL load", "";
    el_isource_sine_parallel_rc_impedance_cases: "0D", "Electrical circuits", "Sinusoidal current source into a parallel RC - impedance versus frequency (cases)", "";
    el_rectifier: "0D", "Electrical circuits", "Bridge rectifier with capacitor filter", "", Simple;
    el_ev_charger: "0D", "Applications", "EV DC fast charger - active front end and dual active bridge (150-1000 V)", "", Advanced;
    el_ev_charger_step: "0D", "Applications", "EV DC fast charger - output voltage setpoint steps (150-1000 V)", "", Advanced;
    opt_ev_charger_dab: "0D", "Applications", "EV fast charger (75 kW DAB) - efficiency versus AC harmonics (Pareto)", "", Advanced;
    el_sst_ev_dcfc: "0D", "Applications", "SST EV DC fast charger - 4.16 kV grid, 9 series cells, 150-1000 V cases", "", Advanced;
    el_sst_ev_dcfc_load_step: "0D", "Applications", "SST EV DC fast charger - 13.8 kV grid, 1 MW charging-power steps (1000 V)", "", Advanced;
    opt_sst_dab_design: "0D", "Applications", "SST EV DC fast charger - DAB turns ratio, inductance and frequency optimization (400 V pack)", "", Advanced;
    opt_sst_afe_filter: "0D", "Applications", "SST EV DC fast charger - AFE boost inductor and switching frequency (13.8 kV, Pareto)", "", Advanced;
    el_induction_vhz: "0D", "Electrical drives", "Induction motor V-Hz start-up", "";
    el_vhz_inverter_modulation_cases: "0D", "Electrical drives", "Three-phase inverter modulation - SPWM, SVPWM and DPWM switching loss (cases)", "";
    el_inverter3_ideal_switch_modulation_index_cases: "0D", "Electrical drives", "Three-phase inverter with ideal switches - phase current versus modulation index (cases)", "";
    el_pmsm_foc: "0D+3D", "Electrical drives", "PMSM with FOC driving a Chrono flywheel", "";
    el_dc_motor_arm: "0D+3D", "Electrical drives", "DC motor lifting a Chrono arm (H-bridge, PI control)", "";
    el_pmsm_load_step: "0D", "Electrical drives", "PMSM speed control - load step and reversal", "";
    el_pmsm_torque_flywheel: "0D", "Electrical drives", "PMSM torque control accelerating a flywheel", "";
    el_pmsm_saturated_lut: "0D", "Electrical drives", "PMSM nonlinear 2D flux-linkage LUT - linear versus saturated drive", "";
    el_pmsm_servo_arm: "0D+3D", "Electrical drives", "PMSM servo swinging a robot arm (speed profile)", "";
    el_pmsm_switching: "0D", "Electrical drives", "PMSM drive with a switching IGBT inverter (losses, Tj)", "";
    eff_pmsm_wltp: "0D", "Applications", "PMSM efficiency map and WLTP drive-cycle energy (EV traction machine)", "", Advanced;
    el_dc_reversing: "0D", "Electrical drives", "DC drive reversing with regenerative braking", "";
    el_dc_generator_brake: "0D", "Electrical drives", "DC generator braking a flywheel", "";
    el_induction_brake_load: "0D", "Electrical drives", "Induction motor V-Hz with a Chrono brake load", "";
    el_heater_selfheating: "0D", "Electrical circuits", "Resistive heaters - self-heating and cooling (heat transfer)", "", Simple;
    el_ntc_inrush: "0D", "Electrical circuits", "NTC inrush limiter - self-heating lowers the resistance", "";
    el_dc_motor_thermal: "0D", "Electrical drives", "DC motor winding heating under a duty cycle", "";
    el_induction_thermal: "0D", "Electrical drives", "Induction motor start-up - winding heating", "";
    th_resistor_heatsink: "0D", "Heat transfer", "Power resistor on a heat sink (conduction, convection, radiation)", "", Simple;
    cal_thermal_rc_bench: "0D", "Heat transfer", "Calibration bench - thermal RC fitted to a measured temperature record", "", Advanced;
    pinn_heatsink_thermal_opt: "0D", "Heat transfer", "Heat sink sizing with a PINN surrogate - junction temperature versus area", "", Advanced;
    opt_thermal_adjoint_heatsink: "0D", "Heat transfer", "Thermal heatsink sizing with exact adjoint L-BFGS-B", "", Advanced;
    th_fe_heatsink_plate: "0D+3D", "Heat transfer", "Resistor heating an FE heat-sink plate (lumped-FE coupling)", "";
    th_fe_inflated_wall: "3D", "Heat transfer", "Boundary-layer inflation on a heated FE wall (semi-infinite solid check)", "";
    th_ev_cable_cooling: "0D", "Applications", "Liquid-cooled EV charging cable - oil loop, pump, radiator, pin heating", "", Advanced;
    th_delphi_datacenter_rack: "0D", "Applications", "Electronics DELPHI packages and data-center cooling loop", "", Advanced;
    th_s2s_parallel_plates: "0D", "Heat transfer", "S2S radiation between two large parallel plates", "", Simple;
    th_s2s_cube_reradiating: "0D", "Heat transfer", "S2S radiation in a cube with reradiating walls", "";
    th_s2s_solar_plate: "0D", "Heat transfer", "Sunlit plate radiating to the sky (S2S solar load)", "";
    th_pcm_thermal_battery: "0D", "Heat transfer", "PCM thermal battery - paraffin charge and discharge", "";
    th_heat_pipe_pcm_slab_buffer: "0D", "Heat transfer", "Heat pipe with capillary limit feeding a 1D PCM slab - thermal buffer for a pulsed load", "";
    ctl_swappable_fidelity_subasm: "0D", "Heat transfer", "Swappable-fidelity heatsink subassembly with lookup-table power schedule", "";
    el_ev_battery_thermal: "0D", "Applications", "EV battery module - drive-cycle heating and PID-controlled liquid cooling", "", Advanced;
    el_battery_runaway_propagation: "0D", "Reactive heat transfer", "Battery thermal runaway - internal short and cell-to-cell propagation", "", Advanced;
    el_pv_offgrid: "0D", "Applications", "Off-grid PV system - module, LFP battery and load over a day", "";
    el_peltier_fridge: "0D", "Applications", "Thermoelectric fridge with PID control, and an exhaust heat generator", "";
    el_peltier_module_cooling_thermostat_limit_cycle: "0D", "Applications", "Thermoelectric module cooling with a closing thermostat - limit cycle", "";
    th_room_thermostat: "0D", "Applications", "Room heating with a thermostat over a winter day", "";
    ctl_pump_flow_cooling: "0D", "Heat transfer", "Liquid-cooled power electronics - PID pump speed with a load step", "";
    el_loudspeaker: "0D", "Electrical circuits", "Loudspeaker driver - impedance curve and Thiele-Small parameters", "";
    el_loudspeaker_radiation: "0D+3D", "Acoustics (WBM)", "Loudspeaker in a baffle - amplifier to radiated sound", "", Advanced;
    el_sallen_key_ac: "0D", "Electrical circuits", "Sallen-Key active low-pass - AC sweep", "", Simple;
    el_bridge_dc: "0D", "Electrical circuits", "Wheatstone bridge and diode - DC operating point", "", Simple;
    el_cmos_inverter: "0D", "Semiconductors", "CMOS inverter - DC voltage transfer characteristic", "", Simple;
    el_cmos_logic_gates: "0D", "Semiconductors", "CMOS logic gates - truth table, propagation delay and rail current", "";
    el_ring_oscillator: "0D", "Semiconductors", "CMOS ring oscillator - 5-stage GHz limit cycle", "";
    el_sram_6t: "0D", "Semiconductors", "6T CMOS SRAM cell - read stability and write flip", "";
    el_cmos_adder_4bit: "0D", "Semiconductors", "4-bit CMOS ripple-carry adder (hierarchical subassemblies)", "", Advanced;
    el_cmos_die_thermal: "0D+3D", "Semiconductors", "CMOS ring oscillator on 3D FE silicon die with CFD heatsink cooling", "", Advanced;
    el_logic_gate_driver: "0D", "Semiconductors", "Mixed-signal gate driver - Schmitt, dead-time logic and BJT totem-pole", "";
    el_bjt_diff_pair: "0D", "Semiconductors", "BJT differential pair - tanh transfer and Bode response", "";
    el_mixed_signal_opamp_adc_dac_counter: "0D", "Semiconductors", "Mixed-signal chain - op-amp, comparator, ADC / DAC and flip-flop counter", "";
    el_logic_latch_flipflop_gate_functions: "0D", "Semiconductors", "Digital building blocks - D latch, edge-triggered flip-flops and gate functions (truth tables)", "";
    el_dff_reset_modes_async_low_sync_high: "0D", "Semiconductors", "D flip-flop reset modes - asynchronous high and low, synchronous high", "";
    el_igbt_chopper_half_bridge_h_bridge: "0D", "Semiconductors", "IGBT converters - discrete IGBT chopper, half bridge and H-bridge from one 400 V link", "";
    el_half_bridge_leg_models_devices_carriers_cases: "0D", "Semiconductors", "Half-bridge leg - averaged and switching models, MOSFET and ideal switch, three carriers (cases)", "";
    el_h_bridge_open_loop_modes_carrier_ripple_cases: "0D", "Semiconductors", "H-bridge open-loop modes (complementary legs, zero, square wave) and carriers - RL ripple (cases)", "";
    el_dual_active_bridge_phase_shift_power_cases: "0D", "Semiconductors", "Dual active bridge - power transfer versus phase shift (cases)", "";
    el_pwm_source_carrier_pulse_position_cases: "0D", "Semiconductors", "PWM voltage source - trailing, leading and centre-aligned carriers (cases)", "";
    opt_cmos_inverter_delay_power: "0D", "Semiconductors", "Electro-thermal MOSFET inverter - switching delay versus power (Pareto)", "", Advanced;
    el_adc_dac_bit_bus_round_trip: "0D", "Semiconductors", "Mixed-signal bit bus - 8-bit ADC wired to an 8-bit DAC through b0 … b7", "";
    el_logic_cell_supply_die_heat: "0D", "Semiconductors", "Logic cells on one die - supply rails, truth tables and heat into a thermal mass", "";
    el_igbt_inductor_heatsink_chopper: "0D", "Semiconductors", "Chopper on a shared heat sink - IGBT, freewheel diode and inductor winding heat one thermal mass", "";
    el_pnp_pmos_opamp_stage_heat: "0D", "Semiconductors", "Self-heating PNP, PMOS and op-amp stages - device losses into thermal masses", "";
    el_adc_sig_word_dac_gain_round_trip: "0D", "Semiconductors", "ADC word over the control-signal interface into a DAC with twice the full scale", "";
    el_npn_heat_node_dissipation: "0D", "Semiconductors", "NPN transistor dissipation V_CE I_C + V_BE I_B heating a thermal node", "";
    el_afe_grid_rectifier: "0D", "Semiconductors", "Three-phase Active Front-End (AFE) PWM rectifier with PLL and DC-link regulation", "";
    mc_tolerance_stackup_circuit_thermal: "0D", "Electrical circuits", "Electro-thermal tolerance stack-up - correlated Monte Carlo and Sobol indices", "", Advanced;
    el_flyback_coupled_inductors: "0D", "Electrical circuits", "Flyback converter - coupled inductors, voltage-controlled switch and volt-second balance", "";
    el_transformer_dependent_sources: "0D", "Electrical circuits", "Transformer with dependent sources - current sensing, current mirror and transconductance buffer", "";
    el_saturable_inductor_flux_models: "0D", "Electrical circuits", "Saturable inductor - flux-linkage step under three saturation models (cases)", "";
    mag_c_core_reluctance: "0D", "Magnetics", "Saturable C-core with air gap (0D reluctance network)", "";
    mag_solenoid_actuator: "0D+3D", "Magnetics", "Solenoid actuator - plunger pull-in and 3D guide", "";
    mag_core_loss_steinmetz_bertotti_ac: "0D", "Magnetics", "Core loss of a gapped M19 core in an AC sweep - Steinmetz and Bertotti models (cases)", "";
    mag_core_jiles_atherton_hysteresis_loop: "0D", "Magnetics", "Hysteresis loop and core loss of an M19 core - Bertotti and Jiles-Atherton models (cases)", "";
    mag_pm_air_gap_fringing_models: "0D", "Magnetics", "Permanent-magnet circuit with air-gap fringing - Square pole, McLyman and Carter (cases)", "";
    el_solenoid_flux_lut_pull_in_saturation: "0D", "Magnetics", "Solenoid with a 2D flux-linkage table psi(i, x) - pull-in against a hard stop with core saturation", "";
    mag_transformer_eddy: "2D", "Magnetics", "E-core transformer - skin depth and eddy-current loss (2D MQS)", "";
    mag_pm_dipole_force: "2D+3D", "Magnetics", "Permanent magnet dipole attraction (2D + 3D mechanics)", "", Advanced;
    mag_induction_heating: "2D", "Magnetics", "Induction heating of a cylindrical billet (2D axi MQS)", "", Advanced;
    mag_axi_solenoid_far_field_cases: "2D", "Magnetics", "Finite solenoid in free space - Tri3 / Tri6 elements and Kelvin far-field versus A = 0 boundary (axisymmetric, cases)", "";
    mag_halbach_cylinder_grades: "2D", "Magnetics", "Halbach dipole cylinder - bore field for four magnet grades (2D, Tri6, Kelvin far-field, cases)", "";
    mag_solid_wire_skin_effect: "2D", "Magnetics", "Skin effect in a round-wire pair - solid conductor winding, eddy loss versus frequency (2D, Tri6)", "";
    mag_axi_conducting_rod_field_diffusion: "2D", "Magnetics", "Field diffusion into a conducting rod after a current step (2D axisymmetric, transient MQS)", "";
    mag_wire_vector_potential_probe: "2D", "Magnetics", "Vector-potential probes around a straight wire (2D planar magnetostatics)", "";
    mag_motor_torque_vib: "0D+2D+3D", "Magnetics", "SPM motor (4-pole, 6-slot) - sliding-band torque and vibro-acoustics", "", Advanced;
    mag_helmholtz_3d: "3D", "Magnetics", "Helmholtz coil pair - uniform 3D axial field (scalar phi_r + Biot-Savart)", "";
    mag_biot_savart_solenoid_rect_loop_3d: "3D", "Magnetics", "Coaxial solenoid and rectangular loop - Biot-Savart sources on the axis (3D scalar potential, closed forms)", "";
    mag_sphere_helmholtz_tet4_tet10_cases: "3D", "Magnetics", "Magnetizable sphere in a Helmholtz field - Tet4 and Tet10 elements on coarse meshes (3D magnetostatics, cases)", "";
    mag_ring_coil_edge_3d_cases: "3D", "Magnetics", "Ring coil in free space - edge-element gauges, CG + AMS solver and outer boundary conditions (3D magnetostatics, cases)", "", Advanced;
    mag_sphere_eddy_loss_edge_harmonic_3d: "3D", "Magnetics", "Aluminium sphere in a ring-coil field - eddy loss versus frequency (3D edge elements, time-harmonic MQS)", "", Advanced;
    mag_sphere_field_diffusion_edge_transient_3d: "3D", "Magnetics", "Field diffusion into an aluminium sphere after a coil current step (3D edge elements, transient MQS)", "", Advanced;
    mag_winding_rl_circuit_0d: "0D", "Magnetics", "Winding on a linear reluctance circuit - voltage step (0D)", "";
    mag_free_housing_reaction: "2D+3D", "Magnetics", "Electromagnet torque between a rotor and a free housing (2D + 3D mechanics)", "", Advanced;
    mag_free_stator_shaft_reaction: "2D", "Magnetics", "Electromagnet torque between a rotor shaft and a free stator shaft (2D + 1D shafts)", "", Advanced;
    mag_reluctance_rotary_on_shaft: "0D", "Magnetics", "Reluctance torque on a spring-loaded shaft (0D + 1D shafts)", "";
    mag_reluctance_plunger_on_body: "0D+3D", "Magnetics", "Reluctance force on a spring-loaded plunger (0D + 3D mechanics)", "";
    mag_winding_heat_0d: "0D", "Magnetics", "Winding copper loss heating a thermal mass (0D magnetics + heat)", "";
    mag_core_loss_heat_0d: "0D", "Magnetics", "Core eddy loss heating a thermal mass (0D magnetics + heat)", "";
    mag_pm_circuit_0d: "0D", "Magnetics", "Permanent magnet and air gap with a temperature step (0D magnetics + heat)", "";
    mag_armature_spring_equilibrium: "2D+3D", "Magnetics", "Electromagnet pulling a spring-mounted armature (2D + 3D mechanics)", "", Advanced;
    mag_solenoid_housing_recoil: "0D+3D", "Magnetics", "Solenoid plunger recoil on a free housing (circuit + shaft + 3D body)", "";
    mag_flux_regulation_loop_0d: "0D", "Magnetics", "Flux regulation through a probe signal (0D magnetics + control)", "";
    mag_field_regulation_loop_2d: "2D", "Magnetics", "Field regulation through a probe signal (2D planar magnetostatics + control)", "", Advanced;
    mag_winding_rl_circuit_2d: "0D+2D", "Magnetics", "Finite-element winding on a voltage source - RL step (0D circuit + 2D magnetics)", "", Advanced;
    mag_winding_heat_2d: "2D", "Magnetics", "Finite-element winding copper loss heating a thermal mass (2D magnetics + heat)", "";
    mag_magnet_temperature_2d: "2D", "Magnetics", "Permanent magnet field at a temperature step (2D magnetostatics + heat)", "";
    mag_axi_eddy_loss_heat: "2D", "Magnetics", "Axisymmetric eddy-current loss heating a thermal mass (2D axisymmetric + heat)", "", Advanced;
    mag_edge_3d_eddy_loss_heat: "3D", "Magnetics", "3D edge-element eddy-current loss heating a thermal mass (3D + heat)", "", Advanced;
    pde_room_modes_2d: "2D", "Acoustics", "2D room acoustic modes - rectangular room eigenfrequencies (P2 FEM)", "", Simple;
    pde_coax_electrostatics: "2D", "Electrostatics", "Coaxial cable cross-section - ln(r) potential and capacitance (curved P2 FEM)", "", Simple;
    pde_heat_slab_cooling: "2D", "Heat transfer", "Aluminium slab quenched at both faces - transient conduction (P2 FEM, BDF2)", "", Simple;
    pde_slab_flux_robin_solvers: "2D", "Heat transfer", "Slab with heat generation, flux and convection sides - P1 / P2 elements and four linear solvers (PDE, cases)", "", Simple;
    pde_sipg_plate_laplace: "2D", "Heat transfer", "Plate with a sinusoidal edge temperature - SIPG discontinuous Galerkin (analytic check)", "", Simple;
    pde_weak_form_anisotropic: "2D", "Heat transfer", "Anisotropic laminate conduction - custom weak form (analytic check)", "", Simple;
    rom_heat_spreader_cases: "2D", "Heat transfer", "Heat spreader - 16-case training set for a parametric field ROM (P2 FEM)", "", Simple;
    rom_thermal_wall: "0D", "Heat transfer", "Brick wall - 3-state OpInf ROM on heat interfaces vs the 8-slice RC wall", "", Intermediate;
    rom_shaft_flywheel_loss: "0D", "Power-train", "Flywheel coasting down against a shaft ROM load", "", Intermediate;
    housing_electric_machines: "0D+3D", "Power-train", "Electric machines on a free housing - momentum of the reaction (PMSM, induction machine, solenoid)", "";
    housing_gas_machines: "0D+3D", "Power-train", "Gas machines on a free housing - momentum of the reaction (turbine, engine cylinder, rotary rotor)", "";
    housing_fluid_machines: "0D+3D", "Power-train", "Fluid machines on a free housing - momentum of the reaction (refrigerant compressor, pump, plunger, cylinder, shaft ROM)", "";
    shaft_clutch_lockup: "0D", "Power-train", "Friction clutch lock-up between two inertias", "";
    shaft_planetary_torque_balance: "0D", "Power-train", "Planetary gear set - torque balance of sun, ring and carrier", "";
    shaft_motor_driveline_reaction: "0D+3D", "Power-train", "Driveline motors on free bodies - rotor against stator, slider against guide", "";
    shaft_motor_driveline_lin_guide_rotation: "0D+3D", "Power-train", "Linear driveline motor - rotation of the guide shaft", "";
    housing_dc_motor_heat: "0D+3D", "Power-train", "DC motor on a free housing with winding heat", "";
    housing_gas_compressor: "0D+3D", "Power-train", "Turbo compressor on a free casing - reaction torque against shaft torque", "";
    ctl_rom_wall_virtual_sensor: "0D", "Heat transfer", "Wall virtual sensor - ROM block estimates wall heat flows from two thermometers", "", Intermediate;
    gas_shock_tube: "1D", "Gas dynamics", "Sod shock tube (exact Riemann solution)", "", Simple;
    gas_organ_pipe: "1D", "Gas dynamics", "Closed tube acoustic resonance (organ pipe)", "", Simple;
    gas_helmholtz: "0D+1D", "Gas dynamics", "Helmholtz resonator ringing", "", Simple;
    gas_blowdown: "0D", "Gas dynamics", "Tank blowdown through a choked orifice", "", Simple;
    gas_blowdown_setup_mechanisms_cases: "0D", "Gas dynamics", "Tank blowdown with each Gas Setup mechanism - gri30, h2o2 and air (cases)", "", Simple;
    gas_composition_forms_filling_line: "0D+1D", "Gas dynamics", "Initial gas composition of a filling line - mole fractions, mass fractions and burned products (reservoir, pipe, tank)", "";
    gas_composition_forms_closed_elements: "0D+1D", "Gas dynamics", "Initial gas composition of closed reactors - mole fractions, mass fractions and burned products (combustor, duct, cylinder)", "";
    gas_pipe_friction_wall_heat_models: "1D", "Gas dynamics", "Pipe friction and wall heat models - Darcy factor, Blasius, Dittus-Boelter wall and a spinning-down duct ring", "";
    gas_throttle_schedule_plenum_filling_and_valve_blowdown: "0D", "Gas dynamics", "Throttle position schedule and timed valve - plenum filling and blowdown (analytic choked flow)", "";
    mc_gas_blowdown_uncertainty: "0D", "Gas dynamics", "Gas tank blowdown - correlated Monte Carlo uncertainty and Sobol indices", "", Advanced;
    gas_pipe_heat_interface_wall_node: "1D", "Gas dynamics", "Heated pipe on a wall node - the pipe heat interface and the exponential approach to the wall temperature", "";
    gas_cv_ignition: "0D", "Combustion", "Constant-volume ignition (Cantera kinetics)", "", Simple;
    gas_combustor_wall_heat_transfer_relaxation: "0D", "Combustion", "Combustor wall heat transfer - closed chamber relaxing to a 600 K wall (analytic exponential)", "";
    gas_chemistry_models_closed_reactors: "0D+1D", "Combustion", "Gas-network chemistry models - equilibrium, one-step and detailed kinetics in closed reactors", "", Advanced;
    gas_muffler_tl: "1D", "Exhaust acoustics", "Expansion chamber muffler - transmission loss", "", Simple;
    gas_open_end_terminations_quarter_wave_cases: "1D", "Exhaust acoustics", "Open-end terminations of a quarter-wave pipe - unflanged, flanged and pressure release (cases)", "";
    gas_horn_profiles_cutoff_cases: "1D", "Exhaust acoustics", "Horn profiles - exponential horn cut-off, area table and cone resonances (cases)", "";
    pinn_muffler_acoustic_opt: "1D", "Exhaust acoustics", "Expansion chamber muffler tuning with a PINN surrogate", "", Advanced;
    gas_exhaust_tl: "1D", "Exhaust acoustics", "Exhaust system - muffler, resonator, tail pipe noise", "";
    ac1d_expansion_chamber_tl: "1D", "Exhaust acoustics", "Expansion chamber muffler - transfer-matrix transmission loss (analytic)", "", Simple;
    ac1d_duct_terminations_input_impedance: "1D", "Exhaust acoustics", "Duct terminations - input impedance of a 1 m tube with six end conditions (end corrections, closed, open, impedance)", "";
    ac1d_area_change_chamber_source_impedances: "1D", "Exhaust acoustics", "Expansion chamber from two area transitions - transmission loss against source impedance", "";
    ac1d_side_branch_resonators: "1D", "Exhaust acoustics", "Duct side branches - Helmholtz resonator and quarter-wave tube (transfer matrices)", "";
    ac1d_extended_tube_perforated_silencers: "1D", "Exhaust acoustics", "Silencers - extended-tube chamber and perforated concentric resonator (transfer matrices)", "";
    ac1d_narrow_tube_lns_losses: "1D", "Exhaust acoustics", "Narrow duct thermoviscous losses - LNS (Zwikker-Kosten / Stinson) versus Kirchhoff", "";
    ac1d_rectangular_duct_viscothermal_losses_cases: "1D", "Exhaust acoustics", "Rectangular duct thermoviscous losses - lossless, Kirchhoff and LNS (cases)", "";
    ac1d_conical_transition_viscothermal_losses_cases: "1D", "Exhaust acoustics", "Conical area change in a narrow duct - Kirchhoff and LNS losses of the transition (cases)", "";
    ac1d_stub_chamber_viscothermal_losses: "1D", "Exhaust acoustics", "Quarter-wave stub and expansion chamber - lossless, Kirchhoff and LNS viscothermal losses", "";
    ac1d_open_flanged_side_tube_cases: "1D", "Exhaust acoustics", "Side tube on a duct - closed quarter-wave and open flanged branch (cases)", "";
    ac1d_baffled_radiation: "3D", "Vibro-acoustics", "Baffled piston and plate - Rayleigh integral radiation (analytic checks)", "";
    rayl_fe_shell_plate_radiation: "3D", "Vibro-acoustics", "Free plate driven by a point force - Rayleigh radiation of an FE shell (Hann window, logarithmic frequencies)", "";
    vac_plate_cavity: "3D", "Vibro-acoustics", "Plate-backed air cavity - two-way vibroacoustic modes (Dowell)", "";
    vac_plate_cavity_walls_elements_cases: "3D", "Vibro-acoustics", "Plate-backed air cavity - P1 / P2 pressure elements and rigid / impedance walls (vibroacoustic cavity, cases)", "";
    vac_plate_cavity_x_min_point_source_cases: "3D", "Vibro-acoustics", "Plate-backed air cavity on the x min face - point source in the cavity, linear and logarithmic sweeps (vibroacoustic cavity, cases)", "";
    gas_engine_single: "0D+1D", "Engines", "Single-cylinder SI engine - gas exchange, combustion, exhaust noise", "";
    vt_ohv_pushrod: "0D", "Engines", "OHV pushrod valvetrain - valve float on a speed ramp", "";
    vt_cam_profile_laws_flat_follower_cases: "0D", "Engines", "Cam profile laws - 3-4-5, cycloidal, harmonic and tabulated lobes on a flat follower (cases)", "";
    vt_follower_faces_hertz_cases: "0D", "Engines", "Follower faces - flat and crowned tappet, finger follower and desmodromic arm (cases)", "";
    vt_desmodromic: "0D", "Engines", "Desmodromic valve versus spring valve - float on a speed ramp", "";
    vt_hydraulic_vva: "0D", "Engines", "Hydraulic lost-motion valve actuation - full lift and early closing", "";
    vt_camless_actuator_spring_types: "0D", "Engines", "Camless hydraulic valve actuator - four valve spring types against the static equilibrium", "";
    vt_camless_actuator_crankshaft_timing: "0D", "Engines", "Camless valve actuator timed by a crankshaft - Chrono shaft interface against a speed function", "";
    vt_closed_oil_column_lift_ratio: "0D", "Engines", "Closed oil column between tappet and valve - hydraulic lift ratio a_in/a_out", "";
    vt_engine_cylinder: "0D+1D", "Engines", "Single-cylinder SI engine with simulated valvetrain (cam-driven valve lift)", "", Advanced;
    gas_engine_i4: "0D+1D", "Engines", "Inline-four engine - 4-into-1 exhaust manifold and muffler noise", "", Advanced;
    gas_engine_i4_ecu: "0D+1D", "Engines", "Inline-four with ECU - throttle, port injection, spark plugs (tip-in and rev)", "", Advanced;
    gas_engine_v8_ecu: "0D+1D", "Engines", "Cross-plane V8 with ECU - dual exhaust burble and throttle blip", "", Flagship;
    gas_engine_wankel_4rotor: "0D+1D+3D", "Engines", "2.6 L 4-Rotor Race Wankel with 4-into-1 Tuned Exhaust - 9000 rpm scream & cutaway 3D", "", Flagship;
    gas_spark_sweep: "0D+1D", "Engines", "Spark timing sweep - MBT, peak pressure and knock (cases)", "";
    opt_gas_spark_timing: "0D+1D", "Engines", "Spark timing and mixture optimization - MBT under knock and pressure limits", "", Advanced;
    gas_engine_3d: "0D+3D", "Engines", "Engine slider-crank in 3D - gas force on a Chrono piston", "";
    gas_hcci: "0D", "Engines", "HCCI engine with detailed Cantera chemistry", "";
    gas_direct_injector_one_step_burn_cases: "0D", "Engines", "Compression-ignition engine - direct fuel injector and Westbrook-Dryer one-step burn, injection timing (cases)", "", Advanced;
    gas_cylinder_motored_adiabatic_closed_cycle_heat_transfer_cases: "0D", "Engines", "Motored closed cylinder - adiabatic isentropic cycle against Woschni and Hohenberg wall heat transfer (cases)", "";
    gas_two_stroke_direct_injection_hohenberg: "0D", "Engines", "Two-stroke engine - port scavenging, direct injection and Hohenberg wall heat transfer", "", Advanced;
    gas_engine_cooling: "0D+1D", "Engines", "Engine cooling system - cylinder wall heat, coolant loop and radiator", "", Advanced;
    gas_turbojet: "0D+3D", "Propulsion", "Turbojet - compressor, combustor, turbine spool, thrust", "", Advanced;
    gas_microturbine_genset: "0D+1D", "Applications", "Micro gas-turbine genset - spool-up, shaft power balance and electrical output", "", Advanced;
    gas_rde: "1D", "Propulsion", "Rotating detonation engine (annular H2-air)", "", Advanced;
    gas_pulse_detonation: "1D", "Propulsion", "Pulse detonation tube", "";
    rocket_nozzle: "1D", "Propulsion", "Rocket nozzle - H2-O2 bell, start-up, chemistry and shock position (cases)", "", Advanced;
    opt_nozzle_contour_shape: "1D", "Propulsion", "Rocket nozzle expansion ratio optimization at sea level", "", Advanced;
    rocket_nozzle_2d: "0D+2D", "Propulsion", "Rocket nozzle 2D axisymmetric - H2-O2 bell start-up with shifting-equilibrium chemistry", "", Advanced;
    rocket_nozzle_2d_double_flux_contacts_cases: "0D+2D", "Propulsion", "Rocket nozzle 2D - contacts between gases, conservative against double flux (cases)", "", Advanced;
    rocket_nozzle_chemistry_models_cases: "1D", "Propulsion", "Rocket nozzle chemistry models - frozen, shifting equilibrium and finite-rate kinetics (cases)", "", Advanced;
    rocket_nozzle_conical_gas_compositions_cases: "0D+1D+2D", "Propulsion", "Conical nozzle on three gas compositions - fuel-air, burned and mass fractions, quasi-1D and 2D (cases)", "", Advanced;
    rocket_nozzle_gimbal_3d: "0D+3D", "Propulsion", "Gimballed rocket nozzle in 3D - side load from a cross flow", "", Flagship;
    ref_fridge_r134a: "0D", "Applications", "Household refrigerator (R-134a) - capillary tube, thermostat cycling", "";
    ref_co2_heat_pump: "0D", "Applications", "Transcritical CO2 heat pump water heater - optimum gas cooler pressure (cases)", "";
    opt_co2_heat_pump_cop: "0D", "Refrigeration", "Transcritical CO2 heat pump - optimal gas cooler pressure", "", Advanced;
    mc_heat_pump_cop_uq: "0D", "Refrigeration", "Transcritical CO2 heat pump - correlated Monte Carlo COP uncertainty", "", Advanced;
    ref_cascade_freezer: "0D", "Applications", "CO2 and R-134a cascade freezer - cold store pull-down", "", Advanced;
    ref_cold_room: "0D", "Applications", "Cold room at -20 C - R-134a condensing unit, pull-down and door openings", "";
    ref_ecompressor_ac: "0D", "Applications", "Electric AC compressor - DC motor, shaft and R-134a cycle cooling a cabin", "", Advanced;
    ref_heat_pump_pid: "0D", "Applications", "Room air conditioner - PID variable speed versus on-off thermostat", "";
    ref_ashp_frost_defrost: "0D", "Applications", "Air-source heat pump - outdoor coil frosting and defrost", "", Advanced;
    th_moist_coil_defrost_modes_cases: "0D", "Applications", "Moist-air coil defrost modes - off, timed interval and on air flow loss (cases)", "", Advanced;
    ref_ahri_eev_superheat: "0D", "Refrigeration", "AHRI 540 compressor map with electronic expansion valve - superheat setpoint steps", "", Advanced;
    ref_r290_vs_r32_heat_pump: "0D", "Refrigeration", "R-290 vs R-32 water-to-water heat pump - same compressor and exchangers", "";
    ref_r134a_parallel_flow_eev_equal_percentage: "0D", "Refrigeration", "R-134a water-to-water heat pump - parallel against counter flow exchangers, equal-percentage electronic valve", "", Advanced;
    ref_r1233zd_high_temp_heat_pump: "0D", "Applications", "High-temperature heat pump with R-1233zd(E) - waste heat to 120 C process water", "", Advanced;
    ref_r454b_heat_pump_glide: "0D", "Refrigeration", "R-454B heat pump with temperature glide - next to R-32 with the same compressor and exchangers", "", Advanced;
    hyd_ev_battery_cooling: "0D", "Applications", "EV battery liquid cooling loop - pump, cold plate, thermostat and radiator", "", Advanced;
    hyd_water_hammer: "0D", "Hydraulics", "Water hammer - fast valve closure in a 100 m steel pipe", "", Simple;
    hyd_pipe_friction_correlations_orifice: "0D", "Hydraulics", "Pipe friction correlations - Colebrook-White, Churchill and Haaland in series with an orifice", "";
    hyd_pipe_user_code_friction_factor_vs_correlations: "0D", "Hydraulics", "Pipe friction factor from user code - Colebrook-White, Haaland and the omp_friction module (analytic flow)", "";
    hyd_valve_characteristics_3way_4way_thermostat: "0D", "Hydraulics", "Control valve characteristics - 2-way, 3-way, 4-way valves and a wax thermostat", "";
    hyd_cooling_loop_hx_arrangements: "0D", "Hydraulics", "Liquid cooling loop - tabulated pump curve, geometric cold plate and heat exchanger flow arrangements", "", Advanced;
    hyd_column_separation: "0D", "Hydraulics", "Column separation - vapour cavities after a fast valve closure", "";
    hyd_cylinder_relief: "0D", "Hydraulics", "Hydraulic cylinder with relief valve - extension against a load, end stop and relief", "";
    hyd_unsteady_friction: "0D", "Hydraulics", "Unsteady friction - laminar water hammer, quasi-steady against Zielke", "";
    hyd_water_hammer_turbulent_unsteady_friction: "0D", "Hydraulics", "Turbulent water hammer - Vardy-Brown unsteady friction, Churchill and Haaland friction and pipe anchoring", "";
    hyd_hose_viscoelastic: "0D", "Hydraulics", "Hydraulic hose - wave speed from the volumetric expansion, viscoelastic creep", "";
    hyd_pipe_usercode_htc: "0D", "Hydraulics", "Pipe heat transfer - built-in Gnielinski vs user-code Dittus-Boelter film coefficient", "", Intermediate;
    hyd_pipe_subvolume_wall_zones: "0D", "Hydraulics", "Pipe with one heat interface per subvolume - four wall zones at 310 to 340 K (analytic cell energy balance)", "";
    hyd_bubbly_cavitation: "0D", "Hydraulics", "Aerated oil - bubbly-mixture wave speed and gaseous cavitation", "", Advanced;
    hyd_aerated_oil_henry_equilibrium_wave_speed: "0D", "Hydraulics", "Aerated oil - Henry equilibrium air model, wave speed against line pressure", "", Advanced;
    hyd_plunger_pump: "0D", "Hydraulics", "Plunger pump element - port-and-helix metering into a 300 bar rail", "";
    hyd_plunger_shaft_driven_cycloidal_cam_table: "0D", "Hydraulics", "Plunger pump on a Chrono camshaft - tabulated cycloidal cam, delivery per stroke and cam torque", "";
    hyd_pump_shaft_motor_torque_affinity_cases: "0D", "Hydraulics", "Centrifugal pump on a Chrono shaft - shaft power, torque and the affinity laws (cases)", "";
    hyd_piezo_injector: "0D", "Hydraulics", "Piezo injector - stack actuator lifting the needle of a 1600 bar nozzle", "", Advanced;
    hyd_injector_cylinder: "0D", "Engines", "Injector into an engine cylinder - liquid fuel line coupled to the cylinder charge", "", Advanced;
    gas_rotary_single_rotor_ecu: "0D+1D", "Engines", "Single-rotor Wankel engine - ECU fueling and ignition, eccentric shaft, wall heat node and lambda sensor", "", Advanced;
    cfd_cylinder_2d: "2D", "Flow past bodies", "Karman vortex street behind a cylinder (Re = 100)", "", Simple;
    cfd_cow: "3D", "Flow past bodies", "Aerodynamics of a cow - wind loads on a Holstein standing on the ground", "", Advanced;
    cfd_sphere_d3q27_3d: "3D", "Flow past bodies", "Flow past a sphere (3D D3Q27, multi-subdomain)", "", Advanced;
    cfd_sphere_fp16s_vs_fp32_cases: "3D", "Flow past bodies", "Flow past a sphere at Re = 20 - FP32 and FP16S storage precision on two lattices (3D CFD, cases)", "";
    cfd_porous_filter_2d: "2D", "Flow past bodies", "Porous filter and inline axial fan in a 2D duct (Darcy-Forchheimer, cases)", "";
    cfd_carreau_yasuda_duct_2d: "2D", "Flow past bodies", "Non-Newtonian shear-thinning flow in a 2D duct (Carreau-Yasuda vs. Newtonian, cases)", "";
    cfd_fwh_sphere_wake_3d: "3D", "Flow past bodies", "Sphere wake noise (3D CFD + FW-H surface)", "", Advanced;
    fvm_cavity_re100: "2D", "Internal flow (finite volume)", "Lid-driven cavity at Re = 100 - steady SIMPLEC versus Ghia et al. (1982)", "", Simple;
    fvm_backstep_sst: "2D", "Internal flow (finite volume)", "Turbulent backward-facing step - k-omega SST reattachment (Driver & Seegmiller)", "", Advanced;
    fvm_backstep_models: "2D", "Internal flow (finite volume)", "Backward-facing step - k-omega SST, GEKO and Reynolds-stress model compared", "", Advanced;
    fvm_t3a_transition: "2D", "Internal flow (finite volume)", "Flat-plate bypass transition (ERCOFTAC T3A) - k-omega SST with and without the gamma model", "", Advanced;
    fvm_backstep_ddes_shielding: "2D", "Internal flow (finite volume)", "Backward-facing step - DDES-shielded hybrid RANS-LES versus unsteady RANS", "", Advanced;
    fvm_backstep_sgs_cases: "2D", "Internal flow (finite volume)", "Backward-facing step - WALE versus Smagorinsky subgrid model in the DDES hybrid (cases)", "", Advanced;
    fvm_radiating_channel: "2D", "Internal flow (finite volume)", "Radiating hot gas in a channel - discrete-ordinates radiation versus convection only", "", Advanced;
    fvm_heated_channel_radiation_quadrature: "2D", "Internal flow (finite volume)", "Heated channel with wall heat flux - gray radiation with S4 and S8 quadrature (cases)", "", Advanced;
    fvm_bump_adjoint: "2D", "Internal flow (finite volume)", "Adjoint shape sensitivity - channel bump pressure drop versus finite differences (cases)", "", Advanced;
    fvm_cavity_discretisation_cases: "2D", "Internal flow (finite volume)", "Lid-driven cavity at Re = 100 - convection scheme, SIMPLE / SIMPLEC and pressure solver (cases)", "", Advanced;
    fvm_couette_startup_moving_wall: "2D", "Internal flow (finite volume)", "Couette flow start-up - moving wall, pressure outlets and Euler vs. BDF2 time stepping (cases)", "", Simple;
    fvm_half_channel_symmetry_cases: "2D", "Internal flow (finite volume)", "Symmetry plane versus wall on the top side of a 2D channel (finite volume, Geometry, cases)", "", Simple;
    fvm_venturi_cavitation_models: "2D", "Internal flow (finite volume)", "Cavitation in a channel throat - Schnerr-Sauer versus Zwart-Gerber-Belamri (cases)", "", Advanced;
    twofluid_bubble_column: "2D", "Internal flow (finite volume)", "Bubble column hold-up - two-fluid model versus the drift-flux relation", "", Simple;
    twofluid_stokes_drag_no_slip_cases: "2D", "Internal flow (finite volume)", "Small bubbles in a narrow column - Stokes and Schiller-Naumann drag, no-slip walls (two-fluid model, cases)", "";
    twofluid_heated_wall_side_fixed_bubble_cases: "2D", "Internal flow (finite volume)", "Heated side walls of a water column - None, Left, Right, Both walls and a boiling wall with fixed bubble diameter (two-fluid model, cases)", "";
    twofluid_bartolomei_boiling: "1D", "Internal flow (finite volume)", "Subcooled flow boiling in a heated tube - two-fluid RPI model versus Bartolomei (1982)", "", Advanced;
    th_fvm_channel_wall_thermal_import_cases: "2D", "Internal flow (finite volume)", "Channel flow with the wall condition imported from the heat network - fixed temperature and heat flux (cases)", "";
    solid_plate_hole_submodel: "2D", "FEA solids", "Plate with a hole - global model and submodel versus Heywood K_t", "", Simple;
    solid_plate_hole_element_plane_cases: "2D", "FEA solids", "Plate with a hole - Q4 and Q8 elements in plane stress and plane strain (cases)", "";
    solid_ring_cyclic_modes: "2D", "Modal", "Ring modes from one 30° sector - cyclic symmetry versus thin-ring theory", "";
    solid_hertz_contact: "2D", "Contact", "Roller on a plate - mortar contact versus Hertz", "", Simple;
    solid_sliding_frictional_heating: "2D", "Contact", "Sliding pad - frictional heat μ·p·v split by effusivity, contact conductance", "";
    solid_sliding_contact_conductance_cases: "2D", "Contact", "Brake pad on a disc - thermal contact conductance: none, constant and Cooper-Mikic-Yovanovich (cases)", "";
    solid_sliding_contact_given_heat_partition_cases: "2D", "Contact", "Sliding contact - frictional heat partition given as a fraction (cases)", "";
    solid_bonded_strip_dual_multiplier_cases: "2D", "Contact", "Bonded steel-aluminium strip in shear - tied mortar interface, standard and dual multipliers (cases)", "";
    vbd_hanging_cable_catenary: "3D", "Contact", "VBD hanging cable - elastic catenary sag", "", Simple;
    vbd_soft_column_self_weight: "3D", "Contact", "VBD soft column - compression under self weight", "", Simple;
    hydroelastic_sphere_on_plane: "3D", "Contact", "Hydroelastic sphere on a plane - normal force from the pressure field", "", Simple;
    solid_centre_crack_tada: "2D", "FEA solids", "Centre-cracked panel - J and interaction integral versus Tada", "", Simple;
    solid_edge_crack_tada_cases: "2D", "FEA solids", "Single-edge cracked panel - K_I against the Tada handbook for three crack lengths (cases)", "", Simple;
    solid_edge_crack_plane_stress_and_strain_cases: "2D", "FEA solids", "Single-edge cracked panel - plane stress versus plane strain, K_I and J (cases)", "", Simple;
    solid_enf_arc_length_snapback: "2D", "Composites", "ENF delamination snap-back - dissipation arc length versus beam theory", "", Advanced;
    solid_dcb_path_control_cases: "2D", "Composites", "Double cantilever beam - mode I delamination with displacement control, arc length and viscous regularization (cases)", "", Advanced;
    solid_rve_fibre_composite: "3D", "Composites", "Glass-epoxy fibre RVE - homogenized stiffness and conductivity", "";
    solid_rve_inclusion_geometry_cases: "3D", "Composites", "Glass/epoxy composite homogenization - spheres, layers and short fibres with three orientation closures (cases)", "";
    solid_drape_hemisphere: "3D", "Composites", "Woven ply draped on a hemisphere - shear angles and ABD", "";
    solid_drape_half_cylinder_developable_zero_shear_cases: "3D", "Composites", "Fabric draping over a half cylinder - developable surface without shear (cases)", "";
    solid_cure_cycle: "0D", "Composites", "Epoxy cure cycle - Kamal-Sourour kinetics, Tg, gel and vitrification", "", Simple;
    solid_cure_adiabatic_runaway_cases: "0D", "Composites", "Adiabatic epoxy cure - thermal runaway and gel time against the starting temperature (cases)", "", Simple;
    cfd_dam_break_2d: "2D", "Free surface and particles", "2D dam break surge front (VOF free surface)", "";
    sph_dam_break_2d: "2D", "Free surface and particles", "2D dam break surge front (SPH)", "", Simple;
    sph_dam_break_3d: "3D", "Free surface and particles", "3D dam break impacting a rigid obstacle (SPH)", "";
    cfd_droplet_laplace_3d: "3D", "Free surface and particles", "3D droplet Laplace pressure jump (VOF surface tension)", "";
    cfd_particles_settling: "3D", "Free surface and particles", "Stokes settling of coupled particles (two-way drag)", "";
    cfd_particles_tracer_vs_inertial_cases: "3D", "Free surface and particles", "Passive tracer and inertial particle released in a uniform stream - Schiller-Naumann relaxation (3D CFD, cases)", "";
    cfd_wave_flume_2d: "2D", "Free surface and particles", "2D numerical wave flume - wetting contact angle (VOF free surface)", "";
    cfd_spray_droplets_evaporation_erosion: "3D", "Free surface and particles", "Droplet evaporation (d²-law) and wall erosion (Finnie) in a still chamber", "";
    cfd_droplet_wet_bulb_cases: "3D", "Free surface and particles", "Water droplet in hot dry air - lumped droplet temperature relaxes to the wet-bulb temperature (d²-law, 3D CFD, cases)", "";
    cfd_vof_fe_hydrostatic_slab_3d: "3D", "Free surface and particles", "Hydrostatic load of a water column on an FE slab (VOF wall pressure → FE loads)", "", Advanced;
    cfd_viscous_funnel_vof: "3D", "Free surface and particles", "3D viscous Carreau-Yasuda funnel pour onto collector plate (VOF)", "", Advanced;
    mpm_granular_sand_slump: "3D", "Free surface and particles", "MPM granular sand slump and rigid sphere impact (Drucker-Prager)", "";
    mpm_bucket_mesh_excavation: "3D", "Free surface and particles", "MPM curved bucket blade mesh excavation in Drucker-Prager sand", "";
    mpm_snowball_impact: "3D", "Free surface and particles", "MPM elastoplastic snowball impact on a rigid wall (Compaction)", "";
    mpm_granular_hopper_repose: "3D", "Free surface and particles", "MPM granular sand hopper discharge and angle of repose (Drucker-Prager)", "";
    sph_hydrostatic_tank: "2D", "Free surface and particles", "SPH hydrostatic tank - pressure profile rho g h", "", Simple;
    sph_inlet_mass_flow: "2D", "Free surface and particles", "SPH nozzle emitter - injected mass flow rho u A", "", Simple;
    sph_sump_heat_balance: "2D", "Free surface and particles", "SPH sump heat balance - body heat = liquid internal energy", "";
    mpm_elastic_column_oedometer: "3D", "Free surface and particles", "MPM elastic column - confined compression under self weight", "";
    cfd_viv_2d: "2D+3D", "Fluid–structure interaction", "Vortex-induced vibration of a spring-mounted cylinder", "", Advanced;
    hydro_sphere_regular_waves: "3D", "Fluid–structure interaction", "Floating sphere in regular waves (TDPF hydrodynamics)", "demo_FSI-TDPF_sphere_reg_waves";
    hydro_sphere_free_decay_irregular_seas: "3D", "Fluid–structure interaction", "Floating sphere - free decay and irregular seas, radiation convolution and state-space (TDPF)", "", Advanced;
    hydro_added_mass_inertial_and_body_axes_rotated_body_cases: "3D", "Fluid–structure interaction", "Added mass in inertial and body axes of a rotated body (cases)", "";
    cfd_flag_2d: "1D+2D", "Fluid–structure interaction", "Flexible flag behind a cylinder (2D, detailed FSI)", "", Advanced;
    cfd_flex_wing: "2D+3D", "Fluid–structure interaction", "Flexible wing (detailed FSI)", "", Advanced;
    cfd_floating_buoy_2d: "2D+3D", "Fluid–structure interaction", "2D buoyant cylinder heave (2-way VOF FSI)", "", Advanced;
    sph_gearbox_splash_3d: "0D+3D", "Fluid–structure interaction", "3D gearbox oil splash churning and cooling (SPH)", "", Advanced;
    cfd_heated_cylinder_2d: "2D", "Convective heat transfer", "Heated cylinders in cross-flow - resolved vs. correlation heat transfer", "";
    cfd_natural_convection_2d: "2D", "Convective heat transfer", "Natural convection from heated cylinders - resolved vs. Churchill-Chu", "";
    cfd_fan_heatsink_3d: "0D+3D", "Convective heat transfer", "Fan-cooled heat sink in a duct (actuator-disk fan)", "", Advanced;
    cfd_frozen_flow_cht_2d: "0D+2D", "Convective heat transfer", "Frozen-flow CHT cooling of a heated electronics block (2D CFD + thermal network)", "", Advanced;
    cfd_reactive_particles_2d: "0D+2D", "Reactive heat transfer", "Ignition of reactive particles in a hot gas stream (Semenov)", "", Advanced;
    cfd_battery_runaway_2d: "0D+2D", "Reactive heat transfer", "Thermal runaway of air-cooled Li-ion cells after an internal short", "", Advanced;
    cfd_chem_reactor_wall_3d: "0D+3D", "Reactive heat transfer", "Hydrogen-air stirred reactor with a flow-cooled shell (Cantera kinetics)", "", Advanced;
    cfd_chem_combustor_hx_3d: "0D+3D", "Reactive heat transfer", "Methane combustor with a finned-tube flue-gas heat exchanger in a duct (Cantera)", "", Advanced;
    cfd_chem_thermal_explosion_3d: "0D+3D", "Reactive heat transfer", "Thermal explosion of hydrogen-air in a heated vessel - the cooling flow decides ignition", "", Advanced;
    cfd_chem_plug_flow_2d: "2D", "Reactive heat transfer", "Hydrogen oxidation in a hot-air channel - conversion vs. Damkohler number (reactions in the lattice)", "", Advanced;
    cfd_chem_calibrated_one_step_cases: "2D", "Reactive heat transfer", "Hydrogen oxidation in a hot-air channel - one-step kinetics calibrated to Cantera ignition delays (2D CFD + Cantera, cases)", "", Advanced;
    cfd_propeller: "0D+3D", "Propellers and rotors", "Propeller thrust stand - thrust, torque, figure of merit, rotor noise (FW-H and wave based)", "", Advanced;
    cfd_rotor_models_cases: "3D", "Propellers and rotors", "Static propeller - actuator disk, re-voxelized blades and immersed-boundary blades compared (3D CFD, cases)", "", Advanced;
    opt_cfd_propeller_surrogate: "0D+3D", "Propellers and rotors", "Propeller blade and RPM optimization - GP surrogate screening", "", Advanced;
    cfd_drone: "0D+3D", "Applications", "Electric quadcopter take-off - battery, ESCs, PMSMs, propellers, motor cooling", "", Flagship;
    chem_flame_temperature: "0D", "Equilibrium", "Adiabatic flame temperature and equilibrium composition (CH4-air)", "", Simple;
    chem_air_dissociation: "0D", "Equilibrium", "Dissociation of air at high temperature", "", Simple;
    chem_composition_forms_methane_air_equilibrium: "0D", "Equilibrium", "Composition forms of methane-air equilibrium - fuel-air, mole and mass fractions, burned products and flame temperature", "";
    chem_thermo_properties: "0D", "Thermodynamic properties", "Thermodynamic properties of air - frozen and equilibrium", "", Simple;
    chem_air_mechanism_properties_equilibrium_transport: "0D", "Thermodynamic properties", "Air mechanism (air.yaml) - properties, equilibrium dissociation and transport against perfect-gas theory", "";
    chem_composition_forms_h2_air_properties_transport: "0D", "Thermodynamic properties", "Composition forms of a stoichiometric H2-air mixture - properties and transport (fuel-air, mole and mass fractions, burned)", "";
    chem_transport_air: "0D", "Transport properties", "Transport properties of air versus temperature", "", Simple;
    chem_ignition_arrhenius: "0D", "Ignition", "Ignition delay versus temperature (Arrhenius plot)", "", Simple;
    chem_ignition_cp_flame_speed_sweeps: "0D", "Ignition", "Ignition delay at constant pressure and volume, and methane flame speed versus temperature and pressure", "";
    chem_composition_forms_h2_ignition_flame: "0D", "Ignition", "Hydrogen-air ignition delay and flame speed from mole and mass fractions, and a counterflow flame (air oxidizer)", "";
    chem_diesel_surrogate_ignition_and_equilibrium: "0D", "Ignition", "Diesel surrogate n-dodecane - ignition delay with an NTC region and adiabatic flame temperature", "";
    chem_flame_speed: "0D", "Flames", "Laminar flame speed versus equivalence ratio", "", Simple;
    chem_reactor_h2: "0D", "Reactors", "Constant-pressure reactor - hydrogen-air auto-ignition", "", Simple;
    chem_reactor_equilibrium_uv_shock_tube: "0D", "Reactors", "Hydrogen explosion - constant-volume and shock-tube reactors against UV equilibrium over a pressure sweep", "";
    chem_reactor_cooled_shell: "0D", "Reactors", "Hydrogen-air reactor with a heat-sink shell - wall heat through the heat interface (Cantera)", "";
    chem_reactor_composition_forms_cases: "0D", "Reactors", "Hydrogen-air reactor initial composition - mole fractions, mass fractions, burned products and air (cases)", "";
    chem_g6_psr_and_flames: "0D", "Reactors", "Cantera steady PSR, kinetics diagnostics and 1D flames", "", Advanced;
    @ wbm::wbm_radiation: "3D", "Acoustics (WBM)", "Sound radiated by a vibrating box (WBM)", "";
    @ wbm::wbm_example: "3D", "Acoustics (WBM)", "WBM acoustic model sweep (pulsating sphere)", "", Simple;
    @ wbm::wbm_cyl_rigid: "2D", "Acoustics (WBM)", "Rigid cylinder (exact reference)", "", Simple;
    @ wbm::wbm_cyl_soft: "2D", "Acoustics (WBM)", "Sound-soft cylinder (exact reference)", "", Simple;
    wbm_cylinder_boundary_conditions_cases: "2D", "Acoustics (WBM)", "Cylinder in a plane wave - rigid, sound-soft and absorbing boundary conditions against the exact series (2D acoustic WBM, cases)", "", Simple;
    wbm_duct_end_rigid_soft_cases: "2D", "Acoustics (WBM)", "Piston-driven duct with a rigid or a sound-soft end wall - resonances against the plane-wave solution (2D acoustic WBM, cases)", "", Simple;
    wbm_example_models_cases: "2D+3D", "Acoustics (WBM)", "WBM example models - scattering and radiation benchmarks of the wave based method (cases)", "", Simple;
    wbm_pulsating_sphere_transient_sources_cases: "3D", "Acoustics (WBM)", "Pulsating sphere in a transient study - velocity amplitude from a constant, a time history or a study channel (WBM, cases)", "";
    wbm_plane_wave_cylinder_transient_sources_cases: "2D", "Acoustics (WBM)", "Plane wave on a rigid cylinder in a transient study - amplitude from a constant, a time history or a study channel (WBM, cases)", "";
    wbm_monopole_transient_sources_cases: "3D", "Acoustics (WBM)", "Point source in a transient study - strength from a constant, a time history or a study channel (WBM, cases)", "";
    wbm_baffle_piston_transient_sources_cases: "2D", "Acoustics (WBM)", "Strip piston in a baffle in a transient study - wall velocity from a constant, a time history or a study channel (WBM, cases)", "";
    @ wbm::wbm_square_rigid: "2D", "Acoustics (WBM)", "Rigid square cylinder", "";
    @ wbm::wbm_two_cylinders: "2D", "Acoustics (WBM)", "Two rigid cylinders (multiple scattering)", "";
    @ wbm::wbm_resonator2d: "2D", "Acoustics (WBM)", "Helmholtz resonator scatterer", "";
    @ wbm::wbm_sonic_crystal: "2D", "Acoustics (WBM)", "Sonic crystal (3x3 rod array)", "";
    @ wbm::wbm_barrier: "2D", "Acoustics (WBM)", "Noise barrier with line source", "";
    @ wbm::wbm_bassreflex: "2D", "Acoustics (WBM)", "Bass-reflex loudspeaker", "";
    @ wbm::wbm_pulsating_cyl: "2D", "Acoustics (WBM)", "Pulsating cylinder (exact reference)", "", Simple;
    @ wbm::wbm_car2d: "2D", "Acoustics (WBM)", "2D car-like cavity", "", Advanced;
    @ wbm::wbm_duct2d: "2D", "Acoustics (WBM)", "Anechoic duct (exact reference)", "", Simple;
    @ wbm::wbm_sphere_rigid: "3D", "Acoustics (WBM)", "Rigid sphere (exact reference)", "", Simple;
    @ wbm::wbm_sphere_soft: "3D", "Acoustics (WBM)", "Sound-soft sphere (exact reference)", "", Simple;
    @ wbm::wbm_cube_rigid: "3D", "Acoustics (WBM)", "Rigid cube", "";
    @ wbm::wbm_cube_source: "3D", "Acoustics (WBM)", "Monopole next to a rigid cube", "";
    @ wbm::wbm_pulsating_sphere: "3D", "Acoustics (WBM)", "Pulsating sphere (exact reference)", "", Simple;
    @ wbm::wbm_room: "3D", "Acoustics (WBM)", "Room with absorbing wall", "";
    @ wbm::wbm_two_rooms: "3D", "Acoustics (WBM)", "Two rooms coupled by a doorway", "", Advanced;
    @ wbm::wbm_cavity3d: "3D", "Acoustics (WBM)", "Non-convex 3D cavity", "", Advanced;
    @ wbm::wbm_c_shape: "2D", "Acoustics (WBM)", "C-shaped scatterer", "";
    @ wbm::wbm_impedance_sphere: "3D", "Acoustics (WBM)", "Impedance sphere (exact reference)", "";
    @ wbm::wbm_ml_transparent: "2D+3D", "Acoustics (WBM)", "Cylinder + transparent level (exact reference)", "", Advanced;
    @ wbm::wbm_ml_crystal: "2D+3D", "Acoustics (WBM)", "Sonic crystal - 5x5 rigid cylinders", "", Advanced;
    @ wbm::wbm_ml_squares: "2D+3D", "Acoustics (WBM)", "Two square cylinders, one level each", "", Advanced;
    @ wbm::wbm_ml_spheres: "2D+3D", "Acoustics (WBM)", "Three rigid spheres (3D)", "", Advanced;
    @ wbm::wbm_piston_baffle: "2D+3D", "Acoustics (WBM)", "Piston in a rigid baffle (exact reference)", "";
    @ wbm::wbm_hemisphere_baffle: "2D+3D", "Acoustics (WBM)", "Hemisphere on a baffle (exact reference)", "";
    @ wbm::wbm_slit_baffle: "2D+3D", "Acoustics (WBM)", "Diffraction through a slit in a baffle", "";
    @ wbm::wbm_outdoor_barrier: "2D+3D", "Acoustics (WBM)", "Outdoor noise barrier on rigid ground", "";
    @ wbm::wbm_engine_block: "3D", "Acoustics (WBM)", "Engine block radiation", "", Advanced;
    @ wbm::wbm_gearbox: "3D", "Acoustics (WBM)", "Ribbed gearbox housing", "", Advanced;
    @ wbm::wbm_cats_eye: "3D", "Acoustics (WBM)", "Cat's eye scattering", "";
    @ wbm::wbm_fe_sphere: "3D", "Acoustics (WBM)", "Rigid sphere via FE-WB (exact reference)", "", Advanced;
    @ wbm::wbm_fe_monopole: "3D", "Acoustics (WBM)", "Monopole inside the FE region (exact reference)", "", Advanced;
    life_cantilever_fatigue: "0D+3D", "Reliability & fatigue", "Cantilever bending fatigue - rainflow, S-N and Miner monitor", "";
    life_mission_profile_aging_bondwire_bearing: "0D", "Reliability & fatigue", "Life monitors on a mission profile - capacitor and insulation aging, bond-wire power cycling, bearing L10", "";
    life_li_ion_capacity_fade_cycling: "0D", "Reliability & fatigue", "Li-ion capacity fade of a continuously cycled 2.3 Ah cell - cycle and calendar laws at three temperatures", "";
    life_mean_stress_corrections_rainflow: "0D", "Reliability & fatigue", "Mean-stress corrections of a rainflow fatigue monitor - Goodman, Gerber, Soderberg, Morrow and Walker (cases)", "";
    life_sn_curve_sources_and_endurance_limit_treatment_cases: "0D", "Reliability & fatigue", "S-N curve definitions and treatment below the endurance limit (cases)", "";
    life_random_vibration_spectral_fatigue_methods: "0D", "Reliability & fatigue", "Random-vibration fatigue - Dirlik, narrow band, Tovo-Benasciutti and Steinberg three-band monitors", "";
    life_igbt_power_cycling: "0D", "Reliability & fatigue", "Inverter power module power cycling - bond-wire LESIT life and solder fatigue", "";
    life_solder_cycling_presets_cases: "0D", "Reliability & fatigue", "Solder joint thermal cycling life - Coffin-Manson, Norris-Landzberg and custom constants (cases)", "";
    life_gearbox_bearing_l10: "0D", "Reliability & fatigue", "Gearbox input bearing life - ISO 281 L10 and L10m", "";
    life_power_module_alt: "0D", "Reliability & fatigue", "SiC power module electro-thermal reliability, ALT and LUT mission profile", "", Advanced;
    life_creep_crack_gear_wear: "0D", "Reliability & fatigue", "Life monitors for creep, fatigue crack growth, gears and wear - closed-form checks of five damage laws", "";
    pcb_buck_hot_loop_thermal: "0D", "Electrical circuits", "PCB buck converter - switching hot loop, DELPHI thermal package and life", "", Flagship;
    pcb_mixed_signal_fpga_adc_si_pi: "0D", "Electrical circuits", "PCB mixed-signal FPGA + ADC - 4-tier PDN target impedance and MTL crosstalk (AC sweep)", "";
    pcb_usb_diff_pair_plane_split: "0D", "Electrical circuits", "PCB USB differential pair - continuous plane versus reference-plane split (cases)", "";
    pcb_chiplet_2p5d_tsv_thermal_warpage: "0D+3D", "Applications", "2.5D chiplet interposer - TSV thermal spreading, micro-bump fatigue and 3D CTE warpage", "", Flagship;
    ev_battery_pack_runaway_propagation: "0D+3D", "Applications", "EV battery pack thermal runaway - 6-cell liquid-cooled module, vent gas, lid overpressure and spacer mitigation", "", Flagship;
    ev_battery_pole_impact_crush: "0D+3D", "Applications", "EV battery pole-impact crush - 3D elastoplastic indentation to internal short and thermal runaway", "", Flagship;
    ev_multiloop_thermal_wltp: "0D", "Applications", "EV multi-loop thermal management - battery, drive unit and dual-zone cabin heat pump (WLTP)", "", Flagship;
    r290_monobloc_heat_pump_scop: "0D", "Applications", "R-290 monobloc heat pump - AHRI 540 map, EEV, frosting defrost, hydronic loop and EN 14825 SCOP sweep", "", Flagship;
    industrial_steam_hp_pcm_tes: "0D", "Applications", "Industrial 150 C heat pump with 1D Stefan-front PCM storage - R-1233zd(E) charge and discharge", "", Flagship;
    ai_datacenter_liquid_cooling_pod: "0D", "Applications", "AI data-center liquid cooling pod - 4x120 kW racks, closed-loop N+1 CDU failover and heat reuse", "", Flagship;
    grid_sic_sst_bess_hum_fault: "0D+3D", "Applications", "1 MW SiC solid-state transformer and BESS bay - LVRT fault, cooling, hum and lifetime", "", Flagship;
    sic_edrive_800v_nvh_life: "0D+3D", "Applications", "800 V SiC electric drive - IPM motor, 2-stage gearbox, cooling jacket, NVH and lifetime", "", Flagship;
    klippel_nonlinear_woofer_binaural: "0D+3D", "Acoustics", "Nonlinear Klippel woofer - binaural stereo, polar directivity and thermal compression", "", Flagship;
    lra_haptic_actuator_psychoacoustics: "0D+3D", "Electrical drives", "Linear resonant actuator (LRA) haptic motor - H-bridge braking, thermal rise and audible buzz", "";
    cryo_slosh_tvc_nozzle_3d: "0D+3D", "Propulsion", "3D VOF cryogenic propellant sloshing, PID TVC nozzle and space radiation", "", Flagship;
    housing_cold_gas_thruster: "1D+3D", "Propulsion", "Cold-gas thruster on a free body - impulse of the nozzle mount", "";
    quad_evtol_aero_acoustics_epnl: "0D+3D", "Propellers and rotors", "Quad-eVTOL 4-rotor 3D aero-acoustics, FW-H noise and motor wash cooling", "", Flagship;
    pharma_bioreactor_mixing_cht: "0D+3D", "Reactors", "3D baffled pharmaceutical bioreactor - Rushton CFD mixing, tracers and jacket CHT", "";
    microfluidic_dep_cell_sorter_bioheat: "3D", "Electrostatics", "3D microfluidic DEP cell sorter - live/dead sorting, electrostatics and bioheat", "";
    fe_capacitor_electrode_pin_rc_charging: "0D+3D", "Electrostatics", "FE parallel-plate capacitor on a circuit node - electrode pin wired through a resistor", "";
    electric_wheel_loader_dig_cycle: "0D+3D", "Applications", "Autonomous electric wheel loader - 3D DEM soil dig cycle and LiDAR/Camera/IMU", "", Flagship;
    humanoid_leg_actuator_codesign: "0D+3D", "Robotics", "Humanoid leg 3-DOF actuator - FOC PMSM drives, bearings, IMU and thermal co-design", "", Flagship;
    wind_gearbox_grid_fault_wec: "0D+3D", "Applications", "Wind 3-stage gearbox under Kaimal inflow, LVRT grid fault and WEC bearing/tooth fatigue", "", Flagship;
    fowt_15mw_bem_tdpf_moorings: "0D+1D+3D", "Applications", "15 MW floating offshore wind turbine - 3D BEM, ANCF catenary moorings and flexible tower", "", Flagship;
    moving_coil_induction_hardening: "0D+2D+3D", "Heat transfer", "Moving-coil induction hardening - 2D axisymmetric MQS, Curie cutback and spray-quench CHT", "", Advanced;
    lpbf_inherent_strain_distortion: "0D+3D", "Thermo-elastic", "LPBF thermo-elastic cantilever - cyclic laser scan, residual distortion and fatigue", "";
    euro7_doc_scr_dpf_cycle: "1D", "Reactive heat transfer", "Exhaust aftertreatment train - DOC exotherm, SCR monolith and DPF pressure drop", "", Advanced;
    dac_thermal_swing_sorbent_bed: "1D", "Heat transfer", "DAC sorbent bed - thermal-swing adsorption and desorption cycle", "";
    pemfc_electrolyzer_bop_p2d_battery: "0D+1D", "Electrical circuits", "Green H2 PEM electrolyzer and fuel cell BoP with P2D Li-ion buffer battery", "", Advanced;
    el_saturable_inductor_flux_current_heat: "0D", "Electrical circuits", "Saturable choke under a current ramp - flux-current curve and winding heating", "";
    fusion_pbli_mhd_blanket_cht: "1D+2D", "Heat transfer", "Liquid-metal blanket duct CHT - MHD pressure drop and heat removal", "", Flagship;
    th_coolant_cooling_and_reversed_pump: "0D", "Heat transfer", "Coolant stream cooling and warming a volume - pump turning backwards, mirrored heat exchange", "", Intermediate;
    th_fe_parallel_plates_radiation_cases: "0D+3D", "Heat transfer", "Facing FE plates exchanging surface-to-surface radiation - heat flows both ways (cases)", "", Intermediate;
    th_two_fe_parts_via_conduction: "0D+3D", "Heat transfer", "Two FE blocks joined through a Conduction - hot part to cold part on one heat network (cases)", "", Intermediate;
    th_two_identical_units_one_node: "0D", "Heat transfer", "Two identical units on one heat node - resistors into a thermal mass, convections from a held plate", "", Simple;
    smr_passive_decay_heat_loop: "0D+1D", "Hydraulics", "Passive natural-circulation thermosyphon - point kinetics and decay-heat removal loop", "";
    th_point_kinetics_fluid_feedback: "0D+2D", "Hydraulics", "Point kinetics thermosyphon with wired fluid domain - coolant buoyancy feedback (cases)", "";
    hyd_static_cold_plate_heated_node: "0D", "Hydraulics", "Static cooling loop - pump, pipe and cold plate on a heated thermal node", "";
    rf_wr90_waveguide_pml_sparams: "2D", "Frequency response", "WR-90 waveguide TE10 S-parameters - 8 to 12 GHz UPML sweep with dielectric slab", "";
    simp_topopt_mbb_bracket: "2D", "FEA solids", "SIMP topology optimization 2D - MBB beam and cantilever bracket (OC vs MMA)", "";
    topopt_ipm_motor_wltc: "2D", "Electrical drives", "EV IPM traction motor rotor topology optimization - WLTC efficiency vs magnet mass", "", Flagship;
    ctl_pid_vhz_frequency_reference: "0D", "Electrical drives", "V/Hz drive with a speed PID - the PID output is the stator frequency reference", "", Intermediate;
    ctl_pid_dc_drive_speed_reference: "0D", "Electrical drives", "DC drive with an outer speed P controller on the drive reference", "", Intermediate;
    drive_pmsm_switching_vs_average: "0D", "Electrical drives", "PMSM drive - switching inverter against the averaged inverter", "";
    drive_induction_generator_flywheel: "0D", "Electrical drives", "Induction machine generating on a free flywheel", "";
    drive_two_pmsm_one_shaft: "0D", "Electrical drives", "Two PMSM drives on one shaft - torques add", "";
    drive_solenoid_heat: "0D", "Electrical drives", "Solenoid winding heat and resistance rise", "";
    el_voice_coil_housing_recoil: "0D+3D", "Electrical drives", "Voice-coil actuator recoil on a free housing (linear momentum & energy)", "";
    el_solenoid_position_control: "0D", "Electrical drives", "Closed-loop solenoid position regulation via sense control signal", "";
    topopt_implicit_gearbox_3d: "3D", "FEA solids", "3D implicit gearbox housing and graded Gyroid TPMS panel - lights-out topology optimization", "", Flagship;
    topopt_coldplate_cht: "2D", "Convective heat transfer", "Fluid and CHT topology optimization 2D - cold plate, 90 deg pipe bend and diffuser", "", Flagship;
    topopt_bracket_stress_am: "2D", "FEA solids", "Advanced solid and thermal topology optimization 2D - AM overhang, stress, modal and heat spreader", "", Advanced;
    topopt_compliant_gripper: "2D", "Mechanisms", "Compliant force inverter and micro-gripper topology optimization 2D", "", Advanced;
    tendon_winch_shaft_hoist: "3D", "Mechanisms", "Winch hoist - a motor torque on a drum shaft reels a spatial tendon", "", Intermediate;
    topopt_wave_inverse_design: "2D", "Frequency response", "RF waveguide and acoustic muffler wave inverse design 2D (Wirtinger adjoint)", "", Advanced;
    topopt_bracket_3d_stress_am: "3D", "FEA solids", "3D continuum structural topology optimization - Hex8 SIMP compliance, stress and 45 deg AM overhang", "", Flagship;
    topopt_coldplate_cht_3d: "3D", "Convective heat transfer", "3D fluid and CHT topology optimization - volumetric cold plate and manifold splitter", "", Flagship;
    fvm_naca_rpi_rve_benchmark: "2D", "Flow past bodies", "NACA-0012 airfoil turbulent aerodynamics - FVM k-omega SST (AoA 0 deg vs 6 deg)", "";
    lidar_telescope_stop_athermalization: "3D", "Thermo-elastic", "LiDAR optical barrel - thermo-elastic STOP athermalization (Al 6061-T6 vs Invar-36)", "", Flagship;
    pneumatic_soft_gripper_bending: "2D", "Robotics", "Pneumatic soft gripper finger - coupled ideal-gas cavity and Neo-Hookean bending", "";
    robot_two_link_osc_gravity_hold: "3D", "Robotics", "Planar 2R arm held by an operational-space controller - gravity compensation without drift", "", Advanced;
    nitinol_stent_pulsatile_fsi: "3D", "Fluid–structure interaction", "Superelastic Nitinol vascular stent - RRF/COF deployment hysteresis (37 C vs 22 C)", "", Flagship;
    crash_tube_johnson_cook_taylor: "3D", "FEA solids", "EV crash rail dynamic axial impact - guided rigid impactor on Al 6061-T6 J2 solid", "";
    solid_thermal_interface_wiring_cases: "2D+3D", "FEA solids", "Solid analysis components with a thermal boundary wired - thermo-mechanical response at 300 K vs 600 K (cases)", "";
    tie_rbe3_offset_moment: "3D", "FEA solids", "RBE3 coupling with an offset reference point - moment transfer", "";
    tie_rbe2_tip_mass_modal: "3D", "FEA solids", "Cantilever with a tip mass on an RBE2 tie - modal and frequency response", "";
    scroll_compressor_pv_leakage_map: "0D", "Refrigeration", "Variable-speed scroll compressor - PMSM FOC drive, R-134a EEV loop and bearing L10", "", Advanced;
    aeroelastic_wing_flutter_vg: "2D+3D", "Fluid–structure interaction", "Aeroelastic flexible wing flutter - 3D LBM airflow and Reissner shell IBM FSI", "", Flagship;
    sph_submerged_block_buoyancy: "2D", "Fluid–structure interaction", "SPH submerged block - Archimedes buoyancy force", "";
    opt_ev_battery_cold_plate_pareto: "0D", "Applications", "EV battery cold-plate cooling - peak cell temperature versus pumping power (Pareto)", "", Flagship;
    opt_sic_edrive_inverter_motor_pareto: "0D", "Applications", "800 V SiC electric drive co-design - efficiency versus junction temperature (Pareto)", "", Flagship;
    opt_lidar_stop_athermal_adjoint: "3D", "Thermo-elastic", "LiDAR optical barrel athermalization - STOP defocus and mass optimization", "", Flagship;
    th_fe_thermoelastic_bars_network_heated: "0D+3D", "Thermo-elastic", "Thermo-elastic bars heated through the heat network - free expansion and clamped thermal stress (cases)", "", Intermediate;
    opt_fowt_spar_mooring_rdo: "0D+3D", "Applications", "Floating offshore wind spar and mooring - robust design optimization under wave uncertainty", "", Flagship;
    mfg_butt_weld_goldak_thermal: "3D", "Manufacturing", "Butt-weld Goldak 3D thermal & arc-loss fault (cases)", "";
    mfg_tjoint_weld_distortion: "3D", "Manufacturing", "Fillet-welded T-joint distortion and clamping restraint (cases)", "";
    mfg_bolted_flange_step_assembly: "3D", "Manufacturing", "Bolted raised-face pipe flange - pretension and joint diagram", "";
    mfg_cnc_vmc_spindle_chatter_thermal: "0D+3D", "Manufacturing", "CNC VMC spindle regenerative chatter, ballscrew servo & thermal growth (cases)", "", Advanced;
    mfg_cnc_lathe_turning_forces: "0D+1D+3D", "Manufacturing", "CNC slant-bed lathe - Kienzle turning forces, shaft deflection & spindle power", "";
    mfg_mpm_orthogonal_chip_cutting: "3D", "Manufacturing", "MPM orthogonal metal cutting - chip formation and Merchant shear-plane force", "", Advanced;
    mfg_fibre_laser_cutting_distortion: "3D", "Manufacturing", "Fiber laser sheet cutting - Gaussian HAZ width and thermal warpage (cases)", "";
    mfg_waam_robot_cell_deposition: "3D", "Manufacturing", "WAAM robotic multi-pass deposition - interpass cooling and distortion (cases)", "", Advanced;
    mfg_lpbf_metal_printer_multiphysics: "3D", "Manufacturing", "LPBF metal printer - layer-birth inherent strain, recoater clearance & compensation (cases)", "", Advanced;
    mfg_large_format_pellet_extrusion_warp: "0D+3D", "Manufacturing", "Large-format pellet extrusion - heated bed cooling and polymer warpage (cases)", "";
    mfg_plc_mdr_conveyor_vision_line: "0D+3D", "Manufacturing", "PLC 6-zone MDR accumulation conveyor & vision tunnel (cases)", "", Advanced;
    mfg_plc_cobot_cnc_tending_cell: "0D+3D", "Manufacturing", "PLC SFC cobot CNC tending cell & door interlock fault (cases)", "", Advanced;
    mfg_amr_factory_lidar_nav: "0D+3D", "Manufacturing", "AMR factory aisle navigation - diff-drive & 720-ray LiDAR localization", "", Advanced;
    mfg_robot_camera_weld_inspect: "3D", "Manufacturing", "Robotic camera thermal weld inspection & arc-loss detection (cases)", "", Advanced;
    mfg_battery_module_assembly_station: "0D+3D", "Manufacturing", "EV battery module compression & fastening station - PLC interlock & bolt joint", "", Advanced;
    mfg_control_cabinet_cht_cables: "0D+3D", "Manufacturing", "DIN-rail control cabinet CHT cooling & obstacle-avoiding cable harness (cases)", "";
    mfg_workcell_reach_tipping_opt: "0D+3D", "Manufacturing", "Robotic welding workcell reach, tipping margin & cycle-time optimization", "", Advanced;
    mfg_virtual_welding_cell_flagship: "0D+3D", "Manufacturing", "Virtual robotic welding & manufacturing cell - PLC, VBD tarp, Goldak FEA, vision & LiDAR (cases)", "", Flagship;
}

// ---------------------------------------------------------------------------------------------
// physics groups: first tier of the example browser (second tier: `Demo::topic`)
// ---------------------------------------------------------------------------------------------

/// Physics groups a model simulates, derived from its components (a model belongs to every
/// group it uses): the library's component physics, refined per instance. Electrical components
/// count as mechanics / thermal only when a connection reaches their mechanical / heat interface, and
/// an FE solid part follows its Physics attribute. `gas_setup` (global settings) is ignored.
pub fn physics_of(p: &Project) -> Vec<omp_core::library::Physics> {
    use omp_core::library::{Domain, Physics};
    let mut set = std::collections::BTreeSet::new();
    for c in &p.components {
        let Some(def) = omp_core::library::def(&c.kind) else { continue };
        match c.kind.as_str() {
            "gas_setup" => {}
            // reaction kinetics in the heat network
            "th_reaction" => {
                set.insert(Physics::Thermal);
                set.insert(Physics::Chemistry);
            }
            "fe_solid" => {
                let ph = match c.params.get("physics") {
                    Some(Value::Choice(s)) => s.to_lowercase(),
                    _ => String::new(),
                };
                if ph.contains("heat") || ph.starts_with("thermal") {
                    set.insert(Physics::Thermal);
                } else if ph.contains("electrostatic") {
                    set.insert(Physics::Electric);
                } else {
                    set.insert(Physics::Mechanics);
                    if ph.contains("thermo") {
                        set.insert(Physics::Thermal);
                    }
                }
            }
            k if omp_core::gas::is_gas(k) => {
                // chemistry only where the component runs it; acoustics only where the model has an acoustic device
                let mut v = def.physics();
                v.retain(|x| !matches!(x, Physics::Acoustics | Physics::Chemistry));
                set.extend(v);
                let chem = match c.params.get("chem") {
                    Some(Value::Choice(s)) => Some(s.clone()),
                    _ => match def.param("chem").map(|d| &d.default) {
                        Some(Value::Choice(s)) => Some(s.clone()),
                        _ => None,
                    },
                };
                if matches!(k, "gas_cylinder" | "gas_rotary_rotor" | "gas_combustor") || chem.is_some_and(|s| !s.starts_with("None")) {
                    set.insert(Physics::Chemistry);
                }
                if matches!(k, "gas_mic" | "gas_source" | "gas_helmholtz" | "gas_quarter_wave" | "gas_muffler") {
                    set.insert(Physics::Acoustics);
                }
            }
            k if omp_core::refrig::is_refrig(k) => {
                set.insert(Physics::Fluids);
                set.insert(Physics::Thermal);
                if k == "ref_compressor" && p.connections.iter().any(|x| (x.a.comp == c.id && x.a.interface == "shaft") || (x.b.comp == c.id && x.b.interface == "shaft")) {
                    set.insert(Physics::Mechanics);
                }
            }
            k if omp_core::sph::is_sph(k) => {
                set.insert(Physics::Cfd);
                let get = |key: &str| match c.params.get(key) {
                    Some(Value::Choice(s)) => s.clone(),
                    Some(Value::Bool(b)) => b.to_string(),
                    _ => String::new(),
                };
                let wired = |interface: &str| p.connections.iter().any(|x| (x.a.comp == c.id && x.a.interface == interface) || (x.b.comp == c.id && x.b.interface == interface));
                match k {
                    "sph_domain" if get("thermal") == "true" => {
                        set.insert(Physics::Thermal);
                    }
                    "sph_body" => {
                        if wired("body") {
                            set.insert(Physics::Mechanics);
                        }
                        if !get("heat").is_empty() && get("heat") != "Adiabatic" {
                            set.insert(Physics::Thermal);
                        }
                    }
                    _ => {}
                }
            }
            k if omp_core::cfd::is_cfd(k) => {
                set.insert(Physics::Cfd);
                let get = |key: &str| match c.params.get(key) {
                    Some(Value::Choice(s)) => s.clone(),
                    Some(Value::Bool(b)) => b.to_string(),
                    _ => String::new(),
                };
                let wired = |interface: &str| p.connections.iter().any(|x| (x.a.comp == c.id && x.a.interface == interface) || (x.b.comp == c.id && x.b.interface == interface));
                match k {
                    "cfd_domain" if get("thermal") == "true" => {
                        set.insert(Physics::Thermal);
                    }
                    "cfd_body" => {
                        if wired("body") {
                            set.insert(Physics::Mechanics);
                        }
                        if !get("heat").is_empty() && get("heat") != "Adiabatic" {
                            set.insert(Physics::Thermal);
                        }
                    }
                    "cfd_rotor" => {
                        set.insert(Physics::Acoustics);
                        if wired("shaft") || wired("mount") {
                            set.insert(Physics::Mechanics);
                        }
                    }
                    _ => {}
                }
            }
            // control blocks belong to the physics of the inputs they drive
            k if omp_core::control::is_control(k) => {}
            k if k.starts_with("el_") => {
                set.insert(Physics::Electric);
                if matches!(k, "el_saturable_inductor" | "el_solenoid") {
                    set.insert(Physics::Magnetic);
                }
                // self-heating switched on (junction models that are on by default do not count)
                if matches!(c.params.get("thermal"), Some(Value::Bool(true))) && matches!(def.param("thermal").map(|d| &d.default), Some(Value::Bool(false))) {
                    set.insert(Physics::Thermal);
                }
                let interfaces = omp_core::library::interfaces_of(c);
                for cn in &p.connections {
                    for me in [&cn.a, &cn.b] {
                        if me.comp != c.id {
                            continue;
                        }
                        let dom = |r: &omp_core::model::InterfaceRef| interfaces.iter().find(|x| x.name == r.interface).map(|x| x.domain);
                        match dom(me) {
                            Some(Domain::Mech | Domain::Shaft | Domain::Vehicle) => {
                                set.insert(Physics::Mechanics);
                            }
                            Some(Domain::Heat) => {
                                set.insert(Physics::Thermal);
                            }
                            _ => {}
                        }
                    }
                }
            }
            k if omp_core::pde::fvm::model::is_fvm(k) => {
                set.insert(Physics::Cfd);
                if matches!(c.params.get("energy"), Some(Value::Bool(true))) {
                    set.insert(Physics::Thermal);
                }
            }
            k if omp_core::pde::fvm::twofluid_model::is_twofluid(k) => {
                set.insert(Physics::Cfd);
                if matches!(c.params.get("boiling"), Some(Value::Bool(true))) {
                    set.insert(Physics::Thermal);
                }
            }
            _ => set.extend(def.physics()),
        }
    }
    if set.is_empty() {
        // Standalone control / reliability-monitor models without plant components: assign the
        // physics group represented by their monitors or signal-processing blocks so every
        // registered demo belongs to a meaningful group without altering coupled models.
        for c in &p.components {
            match c.kind.as_str() {
                "ctl_life_fatigue" | "ctl_life_bearing" | "ctl_life_crack" | "ctl_life_gear" | "ctl_life_wear" => {
                    set.insert(Physics::Mechanics);
                }
                "ctl_life_creep" => {
                    set.insert(Physics::Mechanics);
                    set.insert(Physics::Thermal);
                }
                "ctl_life_battery"
                | "ctl_life_bondwire"
                | "ctl_life_solder"
                | "ctl_life_aging"
                | "ctl_life_alt"
                | "ctl_life_power_module"
                | "ctl_life_semiconductor"
                | "ctl_life_capacitor"
                | "ctl_life_mission" => {
                    set.insert(Physics::Electric);
                    set.insert(Physics::Thermal);
                }
                "ctl_dq0" | "ctl_pll" | "ctl_grid_fault" => {
                    set.insert(Physics::Electric);
                }
                _ => {}
            }
        }
        if set.is_empty() && p.components.iter().any(|c| omp_core::control::is_control(&c.kind)) {
            set.insert(Physics::Mechanics);
        }
    }
    set.into_iter().collect()
}

/// Physics the components cannot tell: models that are an acoustic problem although built from
/// plain gas-dynamics components (no acoustic source or microphone).
const PHYSICS_EXTRA: &[(&str, omp_core::library::Physics)] = &[("gas_helmholtz", omp_core::library::Physics::Acoustics)];

/// Fast O(1) lookup of the primary physics group(s) associated with a demo `topic`, without
/// constructing any demo models.
///
/// Returns an empty slice for cross-domain `"Applications"` or unrecognized topics so callers
/// know to inspect exact per-demo physics via [`demo_physics_for`] or [`demo_physics`].
pub fn topic_default_physics(topic: &str) -> &'static [omp_core::library::Physics] {
    use omp_core::library::Physics;
    match topic {
        "Acoustics" | "Acoustics (WBM)" | "Exhaust acoustics" => &[Physics::Acoustics],
        "Vibro-acoustics" => &[Physics::Acoustics, Physics::Mechanics],
        "Combustion" | "Flames" | "Ignition" | "Reactors" | "Thermodynamic properties" | "Transport properties" => {
            &[Physics::Chemistry]
        }
        "Reactive heat transfer" => &[Physics::Thermal, Physics::Chemistry],
        "Electrical circuits" | "Electrostatics" | "Semiconductors" => &[Physics::Electric],
        "Electrical drives" => &[Physics::Electric, Physics::Mechanics],
        "Magnetics" => &[Physics::Magnetic],
        "Flow past bodies" | "Free surface and particles" | "Internal flow (finite volume)" | "Propellers and rotors" => {
            &[Physics::Cfd]
        }
        "Fluid–structure interaction" => &[Physics::Cfd, Physics::Mechanics],
        "Convective heat transfer" => &[Physics::Cfd, Physics::Thermal],
        "Gas dynamics" | "Hydraulics" | "Propulsion" => &[Physics::Fluids],
        "Engines" => &[Physics::Fluids, Physics::Mechanics],
        "Refrigeration" => &[Physics::Fluids, Physics::Thermal],
        "Heat transfer" => &[Physics::Thermal],
        "Thermo-elastic" => &[Physics::Mechanics, Physics::Thermal],
        "Composites"
        | "Contact"
        | "Control systems"
        | "Equilibrium"
        | "FEA beams"
        | "FEA shells"
        | "FEA solids"
        | "Frequency response"
        | "Joints"
        | "Mechanisms"
        | "Modal"
        | "Peridynamics"
        | "Power-train"
        | "Reliability & fatigue"
        | "Robotics"
        | "Springs"
        | "Vehicle" => &[Physics::Mechanics],
        _ => &[],
    }
}

/// Lazily computed metadata for a single demo (skips model-map layout).
struct SingleDemoMeta {
    physics: Vec<omp_core::library::Physics>,
    description: String,
    component_kinds: std::collections::HashSet<String>,
}

/// Builds demo `idx` without running the 2D model-map auto-layout pass.
/// Useful for metadata inspection and 3D thumbnail previews that do not depend on canvas coordinates.
pub fn build_raw(idx: usize) -> Option<Project> {
    RAW_DEMOS.get(idx).map(|(_, f)| f())
}

fn collect_components_slice(
    comps: &[omp_core::model::Component],
    subs: &[omp_core::subassembly::SubDef],
    visited_subs: &mut std::collections::HashSet<String>,
    out: &mut std::collections::HashSet<String>,
) {
    for c in comps {
        if let Some(sref) = &c.sub {
            if omp_core::circuit::stdcells::STDCELL_NAMES.contains(&sref.def.as_str()) {
                out.insert(format!("stdcell:{}", sref.def));
            }
            collect_subdef_by_name(&sref.def, subs, visited_subs, out);
        } else if !c.kind.is_empty() && c.kind != omp_core::subassembly::KIND {
            out.insert(c.kind.clone());
        }
    }
}

fn collect_subdef_by_name(
    name: &str,
    subs: &[omp_core::subassembly::SubDef],
    visited_subs: &mut std::collections::HashSet<String>,
    out: &mut std::collections::HashSet<String>,
) {
    if !visited_subs.insert(name.to_string()) {
        return;
    }
    if let Some(def) = subs.iter().find(|s| s.name == name) {
        if omp_core::circuit::stdcells::STDCELL_NAMES.contains(&def.name.as_str()) {
            out.insert(format!("stdcell:{}", def.name));
        }
        collect_components_slice(&def.components, subs, visited_subs, out);
        for var in def.variants.values() {
            collect_components_slice(&var.components, subs, visited_subs, out);
        }
    }
}

/// Collects all component `kind` strings used anywhere in `project` (including nested subassemblies
/// and built-in CMOS standard cells under `"stdcell:<name>"`).
pub fn collect_component_kinds(project: &Project) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    let mut visited_subs = std::collections::HashSet::new();
    collect_components_slice(&project.components, &project.subs, &mut visited_subs, &mut out);
    for frame in &project.nav {
        collect_components_slice(&frame.components, &project.subs, &mut visited_subs, &mut out);
    }
    for sub in &project.subs {
        collect_subdef_by_name(&sub.name, &project.subs, &mut visited_subs, &mut out);
    }
    out
}

static PER_DEMO_META: std::sync::OnceLock<Box<[std::sync::OnceLock<SingleDemoMeta>]>> = std::sync::OnceLock::new();
static DEMO_INDEX_BY_ID: std::sync::OnceLock<std::collections::HashMap<&'static str, usize>> = std::sync::OnceLock::new();

fn demo_index(id: &str) -> Option<usize> {
    DEMO_INDEX_BY_ID
        .get_or_init(|| RAW_DEMOS.iter().enumerate().map(|(i, (k, _))| (*k, i)).collect())
        .get(id)
        .copied()
}

fn demo_meta_at(idx: usize) -> &'static SingleDemoMeta {
    let slots = PER_DEMO_META.get_or_init(|| {
        (0..RAW_DEMOS.len())
            .map(|_| std::sync::OnceLock::new())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });
    slots[idx].get_or_init(|| {
        let (id, raw_build) = RAW_DEMOS[idx];
        let p = raw_build();
        let mut v = physics_of(&p);
        for (extra_id, ph) in PHYSICS_EXTRA {
            if *extra_id == id && !v.contains(ph) {
                v.push(*ph);
            }
        }
        v.sort();
        let component_kinds = collect_component_kinds(&p);
        SingleDemoMeta { physics: v, description: p.description.to_lowercase(), component_kinds }
    })
}

/// Lazily computes and caches the physics groups of a single demo by id (skips layout and does
/// not construct any other demo).
pub fn demo_physics_for(id: &str) -> Option<&'static [omp_core::library::Physics]> {
    demo_index(id).map(|i| demo_meta_at(i).physics.as_slice())
}

/// Lazily computes and caches the lower-case model description of a single demo by id (skips
/// layout and does not construct any other demo).
pub fn demo_description_for(id: &str) -> Option<&'static str> {
    demo_index(id).map(|i| demo_meta_at(i).description.as_str())
}

/// Per-demo data derived from the built models: physics groups, descriptions, and component kinds.
struct DemoInfo {
    physics: Vec<Vec<omp_core::library::Physics>>,
    /// model descriptions, lower case (for the text search of the example library)
    descriptions: Vec<String>,
    /// component kinds used by each demo (for the component filter tree)
    component_kinds: Vec<std::collections::HashSet<String>>,
}

static DEMO_INFO: std::sync::OnceLock<DemoInfo> = std::sync::OnceLock::new();

fn demo_info() -> &'static DemoInfo {
    DEMO_INFO.get_or_init(|| {
        let mut physics = Vec::with_capacity(RAW_DEMOS.len());
        let mut descriptions = Vec::with_capacity(RAW_DEMOS.len());
        let mut component_kinds = Vec::with_capacity(RAW_DEMOS.len());
        for idx in 0..RAW_DEMOS.len() {
            let m = demo_meta_at(idx);
            physics.push(m.physics.clone());
            descriptions.push(m.description.clone());
            component_kinds.push(m.component_kinds.clone());
        }
        DemoInfo { physics, descriptions, component_kinds }
    })
}

/// Component kinds used by every demo (same order as [`demos`]), sharing the layout-free metadata
/// pass with [`demo_physics`].
pub fn demo_component_kinds() -> &'static [std::collections::HashSet<String>] {
    &demo_info().component_kinds
}

/// Physics groups of every demo (same order as [`demos`]). Builds each uncached demo's raw model
/// once without layout; use [`demo_physics_for`] for single-demo lookup, [`topic_default_physics`]
/// for O(1) topic filtering, or [`demo_physics_ready`] + [`demo_physics_prefetch`] from the GUI.
pub fn demo_physics() -> &'static [Vec<omp_core::library::Physics>] {
    &demo_info().physics
}

/// The physics groups if they have been computed already.
pub fn demo_physics_ready() -> Option<&'static [Vec<omp_core::library::Physics>]> {
    DEMO_INFO.get().map(|i| i.physics.as_slice())
}

/// Lower-case model descriptions of every demo (same order as [`demos`]) if they have been
/// computed already (together with the physics groups).
pub fn demo_descriptions_ready() -> Option<&'static [String]> {
    DEMO_INFO.get().map(|i| i.descriptions.as_slice())
}

/// Starts computing the physics groups, descriptions, and component kinds in a low-priority
/// background thread (once).
pub fn demo_physics_prefetch() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("omp-demo-meta".into()).stack_size(64 << 20).spawn(|| {
            #[cfg(target_os = "macos")]
            {
                unsafe extern "C" {
                    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
                }
                unsafe {
                    pthread_set_qos_class_self_np(0x09, 0);
                }
            }
            demo_physics();
        });
    });
}

/// Problem types (topics) of the demos in physics group `ph` (all demos for `None`), in registry
/// order, with the number of demos of each. `phys[i]` are the physics groups of demo `i`.
pub fn topics_in(demos: &[Demo], phys: &[Vec<omp_core::library::Physics>], ph: Option<omp_core::library::Physics>) -> Vec<(&'static str, usize)> {
    let mut out: Vec<(&'static str, usize)> = vec![];
    for (i, d) in demos.iter().enumerate() {
        if ph.is_some_and(|p| !phys.get(i).is_some_and(|v| v.contains(&p))) {
            continue;
        }
        match out.iter_mut().find(|t| t.0 == d.topic) {
            Some(t) => t.1 += 1,
            None => out.push((d.topic, 1)),
        }
    }
    out
}

pub fn n(v: f64) -> Value {
    Value::Num(v)
}
pub fn v3(a: f64, b: f64, c: f64) -> Value {
    Value::Vec3([a, b, c])
}
pub fn ch(s: &str) -> Value {
    Value::Choice(s.into())
}
pub fn f(spec: FnSpec) -> Value {
    Value::Func(spec)
}
pub fn i(v: i64) -> Value {
    Value::Int(v)
}
pub fn b(v: bool) -> Value {
    Value::Bool(v)
}
/// Text attribute value.
pub fn txt(s: &str) -> Value {
    Value::Text(s.into())
}
/// Boolean attribute value `true` (`b` is taken by the builder variable in most examples).
pub fn yes() -> Value {
    Value::Bool(true)
}
/// Boolean attribute value `false`.
pub fn no() -> Value {
    Value::Bool(false)
}
/// Function attribute with a constant value.
pub fn fc(v: f64) -> Value {
    Value::Func(FnSpec::Const { v })
}
/// Minimum-jerk blend of a move from rest to rest: 0 at s = 0, 1 at s = 1, zero velocity and acceleration at both ends.
pub fn min_jerk(s: f64) -> f64 {
    s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
}

/// Builder used by the examples.
pub struct B {
    pub p: Project,
}

impl B {
    pub fn new(name: &str, desc: &str) -> B {
        B { p: Project { name: name.into(), description: desc.into(), ..Default::default() } }
    }
    /// Adds a component; joints given a `pos` are placed in absolute coordinates, bodies
    /// given a `mass` use it (scaled inertia).
    pub fn add(&mut self, kind: &str, name: &str, x: f32, y: f32, params: &[(&str, Value)]) -> u32 {
        let id = self.p.add(kind, [x, y]);
        self.p.rename(id, name);
        for (k, v) in params {
            self.p.set(id, k, v.clone());
        }
        let has = |k: &str| params.iter().any(|(x, _)| *x == k);
        let def = omp_core::library::def(kind);
        if def.map(|d| d.has_location()).unwrap_or(false) && has("pos") && !has("loc_mode") {
            self.p.set(id, "loc_mode", ch("Absolute"));
        }
        if kind == "body" && has("mass") && !has("mass_mode") {
            self.p.set(id, "mass_mode", ch("Given mass (scaled inertia)"));
        }
        if kind == "body"
            && params
                .iter()
                .any(|(k, v)| *k == "mass_mode" && matches!(v, Value::Choice(s) if s == "Point mass"))
        {
            if let Some(aid) = self.p.comp(id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id)) {
                if let Some(c) = self.p.comp_mut(id) {
                    c.geom = None;
                }
                if !self.p.is_geometry_referenced(aid) {
                    self.p.geometries.retain(|g| g.id != aid);
                }
            }
        }
        id
    }
    pub fn con(&mut self, a: u32, pa: &str, b: u32, pb: &str) {
        self.p.connect((a, pa), (b, pb));
    }
    pub fn note(&mut self, x: f32, y: f32, text: &str) {
        self.p.notes.push(Note { pos: [x, y], text: text.into() });
    }
    /// Fixed support wired to `interface` of component `c`.
    pub fn fix(&mut self, c: u32, interface: &str, x: f32, y: f32) -> u32 {
        let s = self.add("fixed_support", &format!("Support{}", self.p.components.len()), x, y, &[]);
        self.con(s, "to", c, interface);
        s
    }
    /// Adds a [`GeometryAsset`] to the project and returns its ID.
    pub fn add_geom(&mut self, asset: GeometryAsset) -> u32 {
        self.p.add_geometry(asset)
    }

    /// Binds component `comp_id` to an existing `GeometryAsset` (`asset_id`), pruning any orphaned auto-default asset.
    pub fn bind_geom(&mut self, comp_id: u32, asset_id: u32) {
        self.bind_geom_ext(comp_id, asset_id, None, None);
    }

    /// Binds component `comp_id` to an existing `GeometryAsset` with optional multi-region tag and 2D open profile name.
    pub fn bind_geom_ext(&mut self, comp_id: u32, asset_id: u32, region: Option<&str>, profile: Option<&str>) {
        let prev = self.p.comp(comp_id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        self.p.bind_geometry(comp_id, asset_id, region.map(str::to_string), profile.map(str::to_string));
        if let Some(old_id) = prev
            && old_id != asset_id
        {
            let still_used = self.p.components.iter().any(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == old_id));
            if !still_used {
                self.p.geometries.retain(|a| a.id != old_id);
            }
        }
    }

    /// Adds `asset` to the project, binds it to `comp_id`, syncs interfaces, and returns the new asset ID.
    pub fn set_geom(&mut self, comp_id: u32, asset: GeometryAsset) -> u32 {
        let id = self.add_geom(asset);
        self.bind_geom(comp_id, id);
        id
    }

    /// Adds `asset` with explicit mesh settings, binds it to `comp_id`, and returns the new asset ID.
    pub fn set_geom_mesh(&mut self, comp_id: u32, mut asset: GeometryAsset, shape: ElemShape, size: f64, min_size: f64, growth: f64) -> u32 {
        asset.mesh_spec = Some(MeshSpec { enabled: true, shape, size, min_size, growth, ..Default::default() });
        self.set_geom(comp_id, asset)
    }

    /// Updates the mesh sizing on the `GeometryAsset` currently bound to `comp_id`.
    pub fn set_geom_size(&mut self, comp_id: u32, size: f64, min_size: f64, growth: f64) {
        let Some(aid) = self.p.comp(comp_id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id)) else { return };
        if let Some(a) = self.p.geometry_mut(aid) {
            let spec = a.mesh_spec.get_or_insert_with(MeshSpec::default);
            spec.enabled = true;
            spec.size = size;
            spec.min_size = min_size;
            spec.growth = growth;
        }
    }
}

pub fn geom_union(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Union, region: None, shape }
}

pub fn geom_sub(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Subtract, region: None, shape }
}

pub fn geom_inter(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Intersect, region: None, shape }
}

pub fn geom_iface(name: &str, entity_kind: GeomEntityKind, sel: GeomSelector) -> GeomInterfaceDef {
    GeomInterfaceDef { name: name.into(), entity_kind, selectors: vec![sel], surface_only: true, frame_axis: None, default_domain: None }
}

pub fn plane_iface(name: &str, point: [f64; 3], normal: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::Plane { point, normal, tol: 1e-6 })
}

pub fn near_iface(name: &str, point: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Point, GeomSelector::Nearest { point })
}

pub fn box_iface(name: &str, min: [f64; 3], max: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::Box { min, max })
}

pub fn all_iface(name: &str) -> GeomInterfaceDef {
    GeomInterfaceDef { name: name.into(), entity_kind: GeomEntityKind::Volume, selectors: vec![GeomSelector::All], surface_only: false, frame_axis: None, default_domain: None }
}

pub fn point_iface(name: &str, pt: [f64; 3], axis: Option<[f64; 3]>) -> GeomInterfaceDef {
    GeomInterfaceDef { name: name.into(), entity_kind: GeomEntityKind::Point, selectors: vec![GeomSelector::Nearest { point: pt }], surface_only: true, frame_axis: axis, default_domain: None }
}

pub fn cad_face_iface(name: &str, feature: u32, face: u32) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::CadFace { feature, face })
}

/// 3D solid box `[lo, hi]` with named interfaces and mesh size.
pub fn solid_box_asset(lo: [f64; 3], hi: [f64; 3], ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let sz = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    GeometryAsset {
        name: "SolidBox".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box { center: v3_num(center), size: v3_num(sz), rot_deg: v3_num([0.0; 3]) })],
        interfaces: ifaces,
        mesh_spec: Some(MeshSpec { enabled: true, shape: ElemShape::Tet4, size, min_size: size, growth: 1.3, ..Default::default() }),
        ..Default::default()
    }
}

/// 1D polyline part with `"end A"` and `"end B"` interfaces plus mesh size.
pub fn line_asset(pts: Vec<[f64; 3]>, mut ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    let (a, z) = (pts[0], pts[pts.len() - 1]);
    let mut v = vec![near_iface("end A", a), near_iface("end B", z)];
    v.append(&mut ifaces);
    let shape = if pts.len() == 2 {
        GeomOp::Line { a: v3_num(a), b: v3_num(z) }
    } else {
        GeomOp::Polyline { pts: pts.into_iter().map(v3_num).collect(), closed: false }
    };
    GeometryAsset {
        name: "Line".into(),
        dim: GeomDim::D1,
        features: vec![geom_union(shape)],
        interfaces: v,
        mesh_spec: Some(MeshSpec { enabled: true, shape: ElemShape::Seg2, size, min_size: size, growth: 1.3, ..Default::default() }),
        ..Default::default()
    }
}

/// 2D planar shell in the XY plane with named interfaces and mesh size.
pub fn shell_asset(features: Vec<GeomFeature>, ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    GeometryAsset {
        name: "Shell".into(),
        dim: GeomDim::D2,
        features,
        interfaces: ifaces,
        mesh_spec: Some(MeshSpec { enabled: true, shape: ElemShape::Quad4, size, min_size: size, growth: 1.3, ..Default::default() }),
        ..Default::default()
    }
}

pub fn box_asset(name: &str, center: [f64; 3], size: [f64; 3], rot: [f64; 3]) -> GeometryAsset {
    let mut a = omp_core::geom::convert::box3d(name, center, size, rot);
    a.mesh_spec = None;
    a
}

pub fn sphere_asset(name: &str, center: [f64; 3], r: f64) -> GeometryAsset {
    let mut a = omp_core::geom::convert::sphere(name, center, r);
    a.mesh_spec = None;
    a
}

pub fn cyl_asset(name: &str, a: [f64; 3], b: [f64; 3], r: f64) -> GeometryAsset {
    let mut asset = omp_core::geom::convert::cylinder(name, a, b, r);
    asset.mesh_spec = None;
    asset
}

pub fn cone_asset(name: &str, a: [f64; 3], b: [f64; 3], ra: f64, rb: f64) -> GeometryAsset {
    let mut asset = omp_core::geom::convert::cone(name, a, b, ra, rb);
    asset.mesh_spec = None;
    asset
}

pub fn rect_asset(name: &str, center: [f64; 2], size: [f64; 2], angle: f64) -> GeometryAsset {
    let mut a = omp_core::geom::convert::rect2d(name, center, size, angle);
    a.mesh_spec = None;
    a
}

pub fn circle_asset(name: &str, center: [f64; 2], r: f64) -> GeometryAsset {
    let mut a = omp_core::geom::convert::circle2d(name, center, r);
    a.mesh_spec = None;
    a
}

pub fn poly_asset(name: &str, pts: Vec<[f64; 2]>) -> GeometryAsset {
    let mut a = omp_core::geom::convert::polygon2d(name, &pts);
    a.mesh_spec = None;
    a
}

pub fn pnum(v: f64) -> ParamNum {
    ParamNum::num(v)
}

pub fn pv2(v: [f64; 2]) -> [ParamNum; 2] {
    v2_num(v)
}

pub fn pv3(v: [f64; 3]) -> [ParamNum; 3] {
    v3_num(v)
}

/// Registers the built-in example library with `omp_core::demo_registry`.
pub fn register() {
    omp_core::demo_registry::register_demo_provider(omp_core::demo_registry::DemoProvider {
        build_by_id_or_index: |id| {
            let all = demos();
            if let Ok(i) = id.parse::<usize>()
                && let Some(d) = all.get(i)
            {
                return Ok((d.build)());
            }
            all.iter()
                .find(|d| d.id == id)
                .map(|d| (d.build)())
                .ok_or_else(|| format!("no example '{id}' (see GET /api/v1/examples)"))
        },
        list_examples_json: |q, dim, want| {
            demo_physics_prefetch();
            let phys = demo_physics_ready();
            let q = q.map(|s| s.to_lowercase());
            demos()
                .iter()
                .enumerate()
                .filter(|(i, d)| {
                    q.as_ref().is_none_or(|q| {
                        d.id.to_lowercase().contains(q)
                            || d.name.to_lowercase().contains(q)
                            || d.topic.to_lowercase().contains(q)
                    }) && dim.is_none_or(|x| d.has_dim(x))
                        && want.is_none_or(|w| phys.and_then(|p| p.get(*i)).is_some_and(|v| v.contains(&w)))
                })
                .map(|(i, d)| {
                    serde_json::json!({
                        "index": i, "id": d.id, "name": d.name, "topic": d.topic, "dim": d.dim,
                        "complexity": format!("{:?}", d.complexity),
                        "physics": phys.and_then(|p| p.get(i)).map(|v| v.iter().map(|x| x.name()).collect::<Vec<_>>()).unwrap_or_default(),
                    })
                })
                .collect()
        },
        example_meta: |id| {
            let all = demos();
            all.iter()
                .enumerate()
                .find(|(i, d)| d.id == id || i.to_string() == id)
                .map(|(i, d)| (i, d.id, d.topic, d.dim))
        },
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use omp_core::library::Physics;

    #[test]
    fn topic_default_physics_and_lazy_single_demo_lookup() {
        assert_eq!(topic_default_physics("Electrical circuits"), &[Physics::Electric]);
        assert_eq!(topic_default_physics("Heat transfer"), &[Physics::Thermal]);
        assert_eq!(topic_default_physics("Acoustics (WBM)"), &[Physics::Acoustics]);
        assert_eq!(topic_default_physics("Refrigeration"), &[Physics::Fluids, Physics::Thermal]);
        assert_eq!(topic_default_physics("Fluid–structure interaction"), &[Physics::Cfd, Physics::Mechanics]);
        assert_eq!(topic_default_physics("Power-train"), &[Physics::Mechanics]);
        assert!(topic_default_physics("Applications").is_empty());

        let phys = demo_physics_for("el_rlc_step").expect("el_rlc_step registered");
        assert!(phys.contains(&Physics::Electric));
        let desc = demo_description_for("el_rlc_step").expect("el_rlc_step description");
        assert!(!desc.is_empty());
        assert!(demo_physics_for("__unknown_demo__").is_none());
        assert!(demo_description_for("__unknown_demo__").is_none());
    }
}

