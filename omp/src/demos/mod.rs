//! Example models: one file per example, registered in [`demos`]. Most are interfaces of the
//! Project Chrono demo programs (named in `Demo::chrono`) built from library components.

use crate::fe::{Area, BoolOp, FePart, Feature, PartDim, Plane, Selector, Shape};
use crate::model::{FnSpec, Note, Project, Value};

pub struct Demo {
    /// stable identifier (file name)
    pub id: &'static str,
    pub dim: &'static str,
    pub topic: &'static str,
    pub name: &'static str,
    /// Project Chrono demo the example is based on ("" if none)
    pub chrono: &'static str,
    pub build: fn() -> Project,
}

macro_rules! demo_mod {
    ($m:ident) => {
        mod $m;
    };
    ($p:ident $m:ident) => {};
}

macro_rules! demos {
    ($($(@ $p:ident ::)? $m:ident : $dim:literal, $topic:literal, $name:literal, $chrono:literal;)*) => {
        $(demo_mod!($($p)? $m);)*
        /// All example models, in library order.
        pub fn demos() -> Vec<Demo> {
            vec![$(Demo { id: stringify!($m), dim: $dim, topic: $topic, name: $name, chrono: $chrono, build: {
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
pub mod layout_flow;
/// Hand-tuned layouts of a few examples.
pub mod layout_hand;
/// Building blocks of the ECU-controlled engine examples.
pub mod engine_kit;

demos! {
    vehicle_launch: "0D", "Power-train", "Vehicle launch: engine, clutch, gearbox", "demo_CH_powertrain";
    torsional_modal: "0D", "Power-train", "Torsional vibration of a shaft line (modal)", "";
    planetary: "0D", "Power-train", "Planetary gear set with brake", "";
    shaft_gearbox: "0D+3D", "Power-train", "Gearbox reaction on a 3D housing", "demo_CH_powertrain";
    freewheel: "0D", "Power-train", "Freewheel (one-way clutch)", "";
    elastic_gear: "0D", "Power-train", "Elastic gear pair with compliant teeth", "";
    hydraulic_crane: "0D+3D", "Mechanisms", "Hydraulic crane (ChHydraulicActuator2)", "demo_MBS_hydraulic_crane";
    hydraulic_actuator: "0D+3D", "Mechanisms", "Hydraulic actuator lifting a mass", "demo_MBS_hydraulic_actuator";
    shaft_to_body: "0D+3D", "Power-train", "Motor → shaft line → flywheel on a 3D hinge", "";
    cantilever_modal: "1D", "Modal", "Cantilever beam modes (Chrono::Modal)", "demo_MOD_analysis";
    modal_reduction: "1D", "Modal", "Craig-Bampton reduced beam (ChModalAssembly)", "demo_MOD_reduction";
    slewing_beam: "1D", "Modal", "Slewing flexible beam with modal reduction", "demo_MOD_slewing_beam";
    beam_pendulum: "1D", "FEA beams", "Flexible beam pendulum", "";
    beams_euler: "1D", "FEA beams", "Euler beams: L-frame under a tip load", "demo_FEA_beamsEuler";
    beams_iga: "1D", "FEA beams", "IGA Cosserat rod: curved beam", "demo_FEA_beamsIGA";
    beams_ancf: "1D", "FEA beams", "ANCF 3333 and 3243 beams", "demo_FEA_beamsANCF";
    beams_static: "1D", "FEA beams", "Timoshenko cantilever: static deflection", "demo_FEA_beams_static";
    beams_rotor: "1D", "FEA beams", "Rotating Timoshenko blade (rotor)", "demo_FEA_beams_rotor";
    cable_mass: "1D", "FEA beams", "Hanging cable with a mass", "demo_FEA_cables";
    cables_sparse_direct: "1D", "FEA beams", "Hanging cable with Pardiso MKL / Apple Accelerate", "demo_FEA_cablesMKL";
    ancf_slope_clamp: "1D", "FEA beams", "ANCF cables: clamped (slope) versus pinned", "demo_FEA_beams_constr";
    helix_spring: "1D", "FEA beams", "Helical spring of Euler beams", "";
    truss: "1D", "FEA beams", "Truss bridge of bar elements", "demo_FEA_truss";
    spring_chain: "1D", "FEA beams", "Chain of ChElementSpring elements", "";
    plate_modal: "2D", "FEA shells", "Clamped plate vibration modes", "";
    harmonic_plate: "2D", "Frequency response", "Harmonic response of a clamped plate", "";
    plate_pressure: "2D", "FEA shells", "Plate under pressure pulse", "";
    shells_reissner: "2D", "FEA shells", "Reissner shell with a hole under load", "demo_FEA_shellsReissner";
    shells_bst: "2D", "FEA shells", "BST thin shell drape", "demo_FEA_shellsBST";
    shells_ancf: "2D", "FEA shells", "ANCF 3423 shell cantilever", "demo_FEA_shellsANCF_3423_3443";
    shells_ancf_3833: "2D", "FEA shells", "ANCF 3833 (8-node) shell cantilever", "demo_FEA_shellsANCF_3833";
    slider_crank: "3D", "Mechanisms", "Slider-crank mechanism", "demo_MBS_crank";
    pendulum: "3D", "Mechanisms", "Simple pendulum", "demo_MBS_pendulum";
    double_pendulum: "3D", "Mechanisms", "Double pendulum", "";
    fourbar: "3D", "Mechanisms", "Four-bar linkage", "demo_MBS_fourbar";
    gears: "3D", "Mechanisms", "Gear train and belt pulley", "demo_MBS_gears";
    motors: "3D", "Mechanisms", "Rotary and linear motors", "demo_MBS_motors";
    ctl_cruise_control: "3D", "Mechanisms", "Cruise control: PID speed hold on a slope through a linear actuator", "";
    rev_limits: "3D", "Joints", "Revolute joint with limits", "demo_MBS_rev_limits";
    prismatic_limits: "3D", "Joints", "Prismatic joint with limits", "demo_MBS_prismatic_limits";
    ujoint: "3D", "Joints", "Universal joint drive shaft", "demo_MBS_ujoint";
    rev_sph: "3D", "Joints", "Revolute-spherical composite joint", "demo_MBS_rev_sph";
    rev_trans: "3D", "Joints", "Revolute-translational composite joint", "demo_MBS_rev_trans";
    planar: "3D", "Joints", "Planar joint", "demo_MBS_planar";
    link_bushing: "3D", "Joints", "Bushings versus kinematic joints", "demo_MBS_link_bushing";
    spring: "3D", "Springs", "Linear and nonlinear spring-dampers", "demo_MBS_spring";
    rot_spring: "3D", "Springs", "Rotational spring-damper", "demo_MBS_rot_spring";
    spring_mass_cases: "3D", "Springs", "Spring-mass oscillator (3 cases)", "";
    vibration_absorber: "3D", "Frequency response", "Tuned vibration absorber (frequency response)", "";
    suspension: "3D", "Springs", "Quarter-car suspension over a bump", "demo_MBS_suspension";
    imposed_motion: "3D", "Mechanisms", "Imposed motion from a CSV-like table", "demo_MBS_imposed_motion";
    earthquake: "3D", "Mechanisms", "Earthquake shaking of a frame", "demo_MBS_earthquake";
    bouncing_balls: "3D", "Contact", "Bouncing balls (SMC contact)", "demo_MBS_collisionSMC";
    collision_nsc: "3D", "Contact", "Bouncing balls (NSC contact)", "demo_MBS_collisionNSC";
    feeder: "3D", "Contact", "Vibratory feeder: parts hop along a shaken tray", "";
    feeder_virtual: "3D", "Contact", "Vibratory feeder (ChFeeder, NSC)", "demo_MBS_feeder";
    robot_two_link_pd: "3D", "Robotics", "Two-link arm: PD control with gravity compensation", "";
    robot_scara: "3D", "Robotics", "SCARA robot pick and place", "";
    robot_arm6_pick_place: "0D+3D", "Robotics", "Six-axis robot pick and place (PMSM joint drives)", "";
    robot_delta: "3D", "Robotics", "Delta robot pick and place (parallelogram forearms)", "";
    robot_diff_drive: "0D+3D", "Robotics", "Differential-drive robot: PMSM wheel drives", "";
    bricks: "3D", "Contact", "Falling stack of bricks", "demo_MBS_bricks";
    friction: "3D", "Contact", "Rolling and sliding friction", "demo_MBS_friction";
    conveyor: "3D", "Contact", "Conveyor belt", "demo_MBS_conveyor";
    spinning_top: "3D", "Contact", "Spinning top", "demo_MBS_spinning_tops";
    particles_conveyor: "3D", "Contact", "Particle cloud poured on a sphere", "";
    granular_settling: "3D", "Contact", "Granular settling (Chrono::Multicore)", "btest_MCORE_settling";
    lock_links: "3D", "Joints", "Brake, trajectory and actuator links (ChLinkLock)", "";
    block_modal: "3D", "FEA solids", "Elastic block modes", "";
    fea_basic: "3D", "FEA solids", "Tetrahedral beam under a static load", "demo_FEA_basic";
    fea_dynamics: "3D", "FEA solids", "Solid hit by a force pulse (Tetra 10)", "demo_FEA_dynamics";
    csg_bracket: "3D", "FEA solids", "Bracket from boolean primitives, graded tet mesh", "";
    hexa_ancf: "3D", "FEA solids", "ANCF 3813 brick cantilever", "demo_FEA_hexaANCF_3813";
    hexa20: "3D", "FEA solids", "Hexa 20 cantilever modes", "";
    hexa_ancf_plastic: "3D", "FEA solids", "Elastoplastic ANCF brick bar (J2, uniaxial pull)", "demo_FEA_hexaANCF_3813_9";
    tied_blocks: "3D", "FEA solids", "Tied non-matching meshes (node-to-face)", "";
    fea_contacts: "3D", "FEA solids", "FEA contacts: soft block and cable (SMC)", "demo_FEA_contacts_SMC";
    fea_contacts_nsc: "3D", "FEA solids", "FEA contacts with NSC and ADMM", "demo_FEA_contacts_NSC";
    thermo_bar: "3D", "Thermo-elastic", "Thermo-elastic bar heating (multiphysics)", "demo_FEA_multiphysics";
    thermal: "3D", "Heat transfer", "Heat conduction in a plate (Tetra 4_P)", "demo_FEA_thermal";
    electrostatics: "3D", "Electrostatics", "Electrostatics between electrodes (Tetra 4_P)", "demo_FEA_electrostatics";
    hyperelastic: "3D", "FEA solids", "Hyperelastic Neo-Hookean block", "";
    peri_elastic: "3D", "Peridynamics", "Peridynamic elastic slab hit by a sphere", "demo_PERI_elastic";
    peri_fracture: "3D", "Peridynamics", "Peridynamic fracture of a brittle slab", "demo_PERI_fracture";
    peri_implicit: "3D", "Peridynamics", "Bond-based implicit peridynamic slab with fracture", "demo_PERI_implicit";
    hmmwv: "3D", "Vehicle", "HMMWV acceleration on rigid terrain", "demo_VEH_HMMWV";
    sedan_lane_change: "3D", "Vehicle", "Sedan double lane change (path follower)", "demo_VEH_paths";
    scm_vehicle: "3D", "Vehicle", "HMMWV on SCM deformable soil", "demo_VEH_SCMTerrain_WheeledVehicle";
    json_vehicle: "3D", "Vehicle", "Vehicle from JSON specification files", "demo_VEH_WheeledJSON";
    m113: "3D", "Vehicle", "M113 tracked vehicle", "demo_VEH_M113";
    truck_payload: "3D", "Vehicle", "Truck with a payload on a spring mount", "";
    assembled_vehicle: "3D", "Vehicle", "Vehicle assembled from subsystem templates", "demo_VEH_WheeledJSON";
    nami_scooter: "3D", "Applications", "Electric scooter over a bump: steering column loads (Nami Burn-E)", "nami_stem (Nami-Simulator)";
    app_wind_turbine: "0D", "Applications", "Wind turbine drivetrain with a grid-connected induction generator", "";
    app_elevator_hoist: "0D+3D", "Applications", "Elevator hoist: PMSM drive lifting a car one floor", "";
    app_washing_machine: "0D+3D", "Applications", "Washing machine spin cycle: unbalanced drum on a suspended tub", "";
    el_rc_step: "0D", "Electrical circuits", "RC step response (analytic check)", "";
    subassembly_rc_bank: "0D", "Electrical circuits", "Subassemblies: bank of three RC branches (analytic check)", "";
    el_rlc_step: "0D", "Electrical circuits", "RLC step response (underdamped)", "";
    el_rlc_ac: "0D", "Electrical circuits", "RLC filter: AC sweep (Bode, impedance)", "";
    el_buck: "0D", "Electrical circuits", "Buck converter with MOSFET / diode losses", "";
    el_boost: "0D", "Electrical circuits", "Boost converter", "";
    el_inverter_rl: "0D", "Electrical circuits", "Three-phase inverter with RL load", "";
    el_rectifier: "0D", "Electrical circuits", "Bridge rectifier with capacitor filter", "";
    el_ev_charger: "0D", "Electrical circuits", "EV DC fast charger: active front end and dual active bridge (150–1000 V)", "";
    el_ev_charger_step: "0D", "Electrical circuits", "EV DC fast charger: output voltage setpoint steps (150–1000 V)", "";
    el_induction_vhz: "0D", "Electrical drives", "Induction motor V/Hz start-up", "";
    el_pmsm_foc: "0D+3D", "Electrical drives", "PMSM with FOC driving a Chrono flywheel", "";
    el_dc_motor_arm: "0D+3D", "Electrical drives", "DC motor lifting a Chrono arm (H-bridge, PI control)", "";
    el_pmsm_load_step: "0D", "Electrical drives", "PMSM speed control: load step and reversal", "";
    el_pmsm_torque_flywheel: "0D", "Electrical drives", "PMSM torque control accelerating a flywheel", "";
    el_pmsm_servo_arm: "0D+3D", "Electrical drives", "PMSM servo swinging a robot arm (speed profile)", "";
    el_pmsm_switching: "0D", "Electrical drives", "PMSM drive with a switching IGBT inverter (losses, Tj)", "";
    el_dc_reversing: "0D", "Electrical drives", "DC drive reversing with regenerative braking", "";
    el_dc_generator_brake: "0D", "Electrical drives", "DC generator braking a flywheel", "";
    el_induction_brake_load: "0D", "Electrical drives", "Induction motor V/Hz with a Chrono brake load", "";
    el_heater_selfheating: "0D", "Electrical circuits", "Resistive heaters: self-heating and cooling (heat transfer)", "";
    el_ntc_inrush: "0D", "Electrical circuits", "NTC inrush limiter: self-heating lowers the resistance", "";
    el_dc_motor_thermal: "0D", "Electrical drives", "DC motor winding heating under a duty cycle", "";
    el_induction_thermal: "0D", "Electrical drives", "Induction motor start-up: winding heating", "";
    th_resistor_heatsink: "0D", "Heat transfer", "Power resistor on a heat sink (conduction, convection, radiation)", "";
    th_fe_heatsink_plate: "0D+3D", "Heat transfer", "Resistor heating an FE heat-sink plate (lumped ↔ FE coupling)", "";
    th_ev_cable_cooling: "0D", "Heat transfer", "Liquid-cooled EV charging cable: oil loop, pump, radiator, pin heating", "";
    el_ev_battery_thermal: "0D", "Heat transfer", "EV battery module: drive-cycle heating and PID-controlled liquid cooling", "";
    el_battery_runaway_propagation: "0D", "Reactive heat transfer", "Battery thermal runaway: internal short and cell-to-cell propagation", "";
    el_pv_offgrid: "0D", "Electrical circuits", "Off-grid PV system: module, LFP battery and load over a day", "";
    el_peltier_fridge: "0D", "Heat transfer", "Thermoelectric fridge with PID control, and an exhaust heat generator", "";
    th_room_thermostat: "0D", "Heat transfer", "Room heating with a thermostat over a winter day", "";
    ctl_pump_flow_cooling: "0D", "Heat transfer", "Liquid-cooled power electronics: PID pump speed with a load step", "";
    el_loudspeaker: "0D", "Electrical circuits", "Loudspeaker driver: impedance curve and Thiele–Small parameters", "";
    el_loudspeaker_radiation: "0D+3D", "Acoustics (WBM)", "Loudspeaker in a baffle: amplifier to radiated sound", "";
    el_sallen_key_ac: "0D", "Electrical circuits", "Sallen–Key active low-pass: AC sweep", "";
    el_bridge_dc: "0D", "Electrical circuits", "Wheatstone bridge and diode: DC operating point", "";
    gas_shock_tube: "1D", "Gas dynamics", "Sod shock tube (exact Riemann solution)", "";
    gas_organ_pipe: "1D", "Gas dynamics", "Closed tube acoustic resonance (organ pipe)", "";
    gas_helmholtz: "0D+1D", "Gas dynamics", "Helmholtz resonator ringing", "";
    gas_blowdown: "0D", "Gas dynamics", "Tank blowdown through a choked orifice", "";
    gas_cv_ignition: "0D", "Combustion", "Constant-volume ignition (Cantera kinetics)", "";
    gas_muffler_tl: "1D", "Exhaust acoustics", "Expansion chamber muffler: transmission loss", "";
    gas_exhaust_tl: "1D", "Exhaust acoustics", "Exhaust system: muffler, resonator, tail pipe noise", "";
    gas_engine_single: "0D+1D", "Engines", "Single-cylinder SI engine: gas exchange, combustion, exhaust noise", "";
    vt_ohv_pushrod: "0D", "Engines", "OHV pushrod valvetrain: valve float on a speed ramp", "";
    vt_desmodromic: "0D", "Engines", "Desmodromic valve versus spring valve: float on a speed ramp", "";
    vt_hydraulic_vva: "0D", "Engines", "Hydraulic lost-motion valve actuation: full lift and early closing", "";
    vt_engine_cylinder: "0D+1D", "Engines", "Single-cylinder SI engine with simulated valvetrain (cam-driven valve lift)", "";
    gas_engine_i4: "0D+1D", "Engines", "Inline-four engine: 4-into-1 exhaust manifold and muffler noise", "";
    gas_engine_i4_ecu: "0D+1D", "Engines", "Inline-four with ECU: throttle, port injection, spark plugs (tip-in and rev)", "";
    gas_engine_v8_ecu: "0D+1D", "Engines", "Cross-plane V8 with ECU: dual exhaust burble and throttle blip", "";
    gas_spark_sweep: "0D+1D", "Engines", "Spark timing sweep: MBT, peak pressure and knock (cases)", "";
    gas_engine_3d: "0D+3D", "Engines", "Engine slider-crank in 3D: gas force on a Chrono piston", "";
    gas_hcci: "0D", "Engines", "HCCI engine with detailed Cantera chemistry", "";
    gas_engine_cooling: "0D+1D", "Engines", "Engine cooling system: cylinder wall heat, coolant loop and radiator", "";
    gas_turbojet: "0D+3D", "Propulsion", "Turbojet: compressor, combustor, turbine spool, thrust", "";
    gas_microturbine_genset: "0D+1D", "Propulsion", "Micro gas-turbine genset: spool-up, shaft power balance and electrical output", "";
    gas_rde: "1D", "Propulsion", "Rotating detonation engine (annular H2–air)", "";
    gas_pulse_detonation: "1D", "Propulsion", "Pulse detonation tube", "";
    rocket_nozzle: "1D", "Propulsion", "Rocket nozzle: H2/O2 bell, start-up, chemistry and shock position (cases)", "";
    rocket_nozzle_2d: "0D+2D", "Propulsion", "Rocket nozzle 2D axisymmetric: H2/O2 bell start-up with shifting-equilibrium chemistry", "";
    rocket_nozzle_gimbal_3d: "0D+3D", "Propulsion", "Gimballed rocket nozzle in 3D: side load from a cross flow", "";
    ref_fridge_r134a: "0D", "Refrigeration", "Household refrigerator (R-134a): capillary tube, thermostat cycling", "";
    ref_co2_heat_pump: "0D", "Refrigeration", "Transcritical CO2 heat pump water heater: optimum gas cooler pressure (cases)", "";
    ref_cascade_freezer: "0D", "Refrigeration", "CO2 / R-134a cascade freezer: cold store pull-down", "";
    ref_cold_room: "0D", "Refrigeration", "Cold room at −20 °C: R-134a condensing unit, pull-down and door openings", "";
    ref_ecompressor_ac: "0D", "Refrigeration", "Electric A/C compressor: DC motor, shaft and R-134a cycle cooling a cabin", "";
    ref_heat_pump_pid: "0D", "Refrigeration", "Room air conditioner: PID variable speed versus on/off thermostat", "";
    cfd_cylinder_2d: "2D", "Flow past bodies", "Kármán vortex street behind a cylinder (Re = 100)", "";
    cfd_cow: "3D", "Flow past bodies", "Aerodynamics of a cow: wind loads on a Holstein standing on the ground", "";
    cfd_viv_2d: "2D+3D", "Fluid–structure interaction", "Vortex-induced vibration of a spring-mounted cylinder", "";
    cfd_flag_2d: "1D+2D", "Fluid–structure interaction", "Flexible flag behind a cylinder (2D, detailed FSI)", "";
    cfd_flex_wing: "2D+3D", "Fluid–structure interaction", "Flexible wing (detailed FSI)", "";
    cfd_heated_cylinder_2d: "2D", "Convective heat transfer", "Heated cylinders in cross-flow: resolved vs. correlation heat transfer", "";
    cfd_natural_convection_2d: "2D", "Convective heat transfer", "Natural convection from heated cylinders: resolved vs. Churchill–Chu", "";
    cfd_fan_heatsink_3d: "0D+3D", "Convective heat transfer", "Fan-cooled heat sink in a duct (actuator-disk fan)", "";
    cfd_reactive_particles_2d: "0D+2D", "Reactive heat transfer", "Ignition of reactive particles in a hot gas stream (Semenov)", "";
    cfd_battery_runaway_2d: "0D+2D", "Reactive heat transfer", "Thermal runaway of air-cooled Li-ion cells after an internal short", "";
    cfd_chem_reactor_wall_3d: "0D+3D", "Reactive heat transfer", "Hydrogen–air stirred reactor with a flow-cooled shell (Cantera kinetics)", "";
    cfd_chem_combustor_hx_3d: "0D+3D", "Reactive heat transfer", "Methane combustor with a finned-tube flue-gas heat exchanger in a duct (Cantera)", "";
    cfd_chem_thermal_explosion_3d: "0D+3D", "Reactive heat transfer", "Thermal explosion of hydrogen–air in a heated vessel: the cooling flow decides ignition", "";
    cfd_chem_plug_flow_2d: "2D", "Reactive heat transfer", "Hydrogen oxidation in a hot-air channel: conversion vs. Damköhler number (reactions in the lattice)", "";
    cfd_propeller: "0D+3D", "Propellers and rotors", "Propeller thrust stand: thrust, torque, figure of merit, rotor noise (FW-H and wave based)", "";
    cfd_drone: "0D+3D", "Propellers and rotors", "Electric quadcopter take-off: battery, ESCs, PMSMs, propellers, motor cooling", "";
    chem_flame_temperature: "0D", "Equilibrium", "Adiabatic flame temperature and equilibrium composition (CH4–air)", "";
    chem_air_dissociation: "0D", "Equilibrium", "Dissociation of air at high temperature", "";
    chem_thermo_properties: "0D", "Thermodynamic properties", "Thermodynamic properties of air: frozen and equilibrium", "";
    chem_transport_air: "0D", "Transport properties", "Transport properties of air versus temperature", "";
    chem_ignition_arrhenius: "0D", "Ignition", "Ignition delay versus temperature (Arrhenius plot)", "";
    chem_flame_speed: "0D", "Flames", "Laminar flame speed versus equivalence ratio", "";
    chem_reactor_h2: "0D", "Reactors", "Constant-pressure reactor: hydrogen–air auto-ignition", "";
    chem_reactor_cooled_shell: "0D", "Reactors", "Hydrogen–air reactor with a heat-sink shell: wall heat through the heat interface (Cantera)", "";
    @ wbm::wbm_radiation: "3D", "Acoustics (WBM)", "Sound radiated by a vibrating box (WBM)", "";
    @ wbm::wbm_example: "3D", "Acoustics (WBM)", "WBM acoustic model sweep (pulsating sphere)", "";
    @ wbm::wbm_cyl_rigid: "2D", "Acoustics (WBM)", "Rigid cylinder (exact reference)", "";
    @ wbm::wbm_cyl_soft: "2D", "Acoustics (WBM)", "Sound-soft cylinder (exact reference)", "";
    @ wbm::wbm_square_rigid: "2D", "Acoustics (WBM)", "Rigid square cylinder", "";
    @ wbm::wbm_two_cylinders: "2D", "Acoustics (WBM)", "Two rigid cylinders (multiple scattering)", "";
    @ wbm::wbm_resonator2d: "2D", "Acoustics (WBM)", "Helmholtz resonator scatterer", "";
    @ wbm::wbm_sonic_crystal: "2D", "Acoustics (WBM)", "Sonic crystal (3×3 rod array)", "";
    @ wbm::wbm_barrier: "2D", "Acoustics (WBM)", "Noise barrier with line source", "";
    @ wbm::wbm_bassreflex: "2D", "Acoustics (WBM)", "Bass-reflex loudspeaker (thesis §6.4)", "";
    @ wbm::wbm_pulsating_cyl: "2D", "Acoustics (WBM)", "Pulsating cylinder (exact reference)", "";
    @ wbm::wbm_car2d: "2D", "Acoustics (WBM)", "2D car-like cavity (thesis §4.3)", "";
    @ wbm::wbm_duct2d: "2D", "Acoustics (WBM)", "Anechoic duct (exact reference)", "";
    @ wbm::wbm_sphere_rigid: "3D", "Acoustics (WBM)", "Rigid sphere (exact reference)", "";
    @ wbm::wbm_sphere_soft: "3D", "Acoustics (WBM)", "Sound-soft sphere (exact reference)", "";
    @ wbm::wbm_cube_rigid: "3D", "Acoustics (WBM)", "Rigid cube", "";
    @ wbm::wbm_cube_source: "3D", "Acoustics (WBM)", "Monopole next to a rigid cube", "";
    @ wbm::wbm_pulsating_sphere: "3D", "Acoustics (WBM)", "Pulsating sphere (exact reference)", "";
    @ wbm::wbm_room: "3D", "Acoustics (WBM)", "Room with absorbing wall", "";
    @ wbm::wbm_two_rooms: "3D", "Acoustics (WBM)", "Two rooms coupled by a doorway", "";
    @ wbm::wbm_cavity3d: "3D", "Acoustics (WBM)", "Non-convex 3D cavity (thesis §5.3)", "";
    @ wbm::wbm_c_shape: "2D", "Acoustics (WBM)", "C-shaped scatterer (Bergen §4.3.2)", "";
    @ wbm::wbm_impedance_sphere: "3D", "Acoustics (WBM)", "Impedance sphere (exact, Bergen §4.3.3)", "";
    @ wbm::wbm_ml_transparent: "2D+3D", "Acoustics (WBM)", "Cylinder + transparent level (exact, Bergen §6.3.1)", "";
    @ wbm::wbm_ml_crystal: "2D+3D", "Acoustics (WBM)", "Sonic crystal: 5×5 rigid cylinders", "";
    @ wbm::wbm_ml_squares: "2D+3D", "Acoustics (WBM)", "Two square cylinders, one level each", "";
    @ wbm::wbm_ml_spheres: "2D+3D", "Acoustics (WBM)", "Three rigid spheres (3D)", "";
    @ wbm::wbm_piston_baffle: "2D+3D", "Acoustics (WBM)", "Piston in a rigid baffle (exact, Bergen §5.2.1)", "";
    @ wbm::wbm_hemisphere_baffle: "2D+3D", "Acoustics (WBM)", "Hemisphere on a baffle (exact, Bergen §5.2.2)", "";
    @ wbm::wbm_slit_baffle: "2D+3D", "Acoustics (WBM)", "Diffraction through a slit in a baffle (Bergen §5.2.3)", "";
    @ wbm::wbm_outdoor_barrier: "2D+3D", "Acoustics (WBM)", "Outdoor noise barrier on rigid ground (Bergen §5.2.4)", "";
    @ wbm::wbm_engine_block: "3D", "Acoustics (WBM)", "Engine block radiation", "";
    @ wbm::wbm_gearbox: "3D", "Acoustics (WBM)", "Ribbed gearbox housing", "";
    @ wbm::wbm_cats_eye: "3D", "Acoustics (WBM)", "Cat's eye scattering (Bergen §4.3.4)", "";
    @ wbm::wbm_fe_sphere: "3D", "Acoustics (WBM)", "Rigid sphere via FE–WB (exact reference)", "";
    @ wbm::wbm_fe_monopole: "3D", "Acoustics (WBM)", "Monopole inside the FE region (exact reference)", "";
}

// ---------------------------------------------------------------------------------------------
// physics groups: first tier of the example browser (second tier: `Demo::topic`)
// ---------------------------------------------------------------------------------------------

/// Physics groups a model simulates, derived from its components (a model belongs to every
/// group it uses): the library's component physics, refined per instance. Electrical components
/// count as mechanics / thermal only when a connection reaches their mechanical / heat interface, and
/// an FE solid part follows its Physics attribute. `gas_setup` (global settings) is ignored.
pub fn physics_of(p: &Project) -> Vec<crate::library::Physics> {
    use crate::library::{Domain, Physics};
    let mut set = std::collections::BTreeSet::new();
    for c in &p.components {
        let Some(def) = crate::library::def(&c.kind) else { continue };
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
            k if crate::gas::is_gas(k) => {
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
                if matches!(k, "gas_cylinder" | "gas_combustor") || chem.is_some_and(|s| !s.starts_with("None")) {
                    set.insert(Physics::Chemistry);
                }
                if matches!(k, "gas_mic" | "gas_source" | "gas_helmholtz" | "gas_quarter_wave" | "gas_muffler") {
                    set.insert(Physics::Acoustics);
                }
            }
            k if crate::refrig::is_refrig(k) => {
                set.insert(Physics::Fluids);
                set.insert(Physics::Thermal);
                if k == "ref_compressor" && p.connections.iter().any(|x| (x.a.comp == c.id && x.a.interface == "shaft") || (x.b.comp == c.id && x.b.interface == "shaft")) {
                    set.insert(Physics::Mechanics);
                }
            }
            k if crate::cfd::is_cfd(k) => {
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
            k if crate::control::is_control(k) => {}
            k if k.starts_with("el_") => {
                set.insert(Physics::Electric);
                // self-heating switched on (junction models that are on by default do not count)
                if matches!(c.params.get("thermal"), Some(Value::Bool(true))) && matches!(def.param("thermal").map(|d| &d.default), Some(Value::Bool(false))) {
                    set.insert(Physics::Thermal);
                }
                let interfaces = crate::library::interfaces_of(c);
                for cn in &p.connections {
                    for me in [&cn.a, &cn.b] {
                        if me.comp != c.id {
                            continue;
                        }
                        let dom = |r: &crate::model::InterfaceRef| interfaces.iter().find(|x| x.name == r.interface).map(|x| x.domain);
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
            _ => set.extend(def.physics()),
        }
    }
    set.into_iter().collect()
}

/// Physics the components cannot tell: models that are an acoustic problem although built from
/// plain gas-dynamics components (no acoustic source or microphone).
const PHYSICS_EXTRA: &[(&str, crate::library::Physics)] = &[("gas_helmholtz", crate::library::Physics::Acoustics)];

static DEMO_PHYSICS: std::sync::OnceLock<Vec<Vec<crate::library::Physics>>> = std::sync::OnceLock::new();

/// Physics groups of every demo (same order as [`demos`]). Builds all example models once
/// (a moment); use [`demo_physics_ready`] + [`demo_physics_prefetch`] from the GUI.
pub fn demo_physics() -> &'static [Vec<crate::library::Physics>] {
    DEMO_PHYSICS.get_or_init(|| {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                demos()
                    .iter()
                    .map(|d| {
                        let mut v = physics_of(&(d.build)());
                        for (id, ph) in PHYSICS_EXTRA {
                            if *id == d.id && !v.contains(ph) {
                                v.push(*ph);
                            }
                        }
                        v.sort();
                        v
                    })
                    .collect()
            })
            .expect("spawn")
            .join()
            .unwrap_or_default()
    })
}

/// The physics groups if they have been computed already.
pub fn demo_physics_ready() -> Option<&'static [Vec<crate::library::Physics>]> {
    DEMO_PHYSICS.get().map(|v| v.as_slice())
}

/// Starts computing the physics groups in a background thread (once).
pub fn demo_physics_prefetch() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().spawn(|| {
            demo_physics();
        });
    });
}

/// Problem types (topics) of the demos in physics group `ph` (all demos for `None`), in registry
/// order, with the number of demos of each. `phys[i]` are the physics groups of demo `i`.
pub fn topics_in(demos: &[Demo], phys: &[Vec<crate::library::Physics>], ph: Option<crate::library::Physics>) -> Vec<(&'static str, usize)> {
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
        let def = crate::library::def(kind);
        if def.map(|d| d.has_location()).unwrap_or(false) && has("pos") && !has("loc_mode") {
            self.p.set(id, "loc_mode", ch("Absolute"));
        }
        if kind == "body" && has("mass") && !has("mass_mode") {
            self.p.set(id, "mass_mode", ch("Given mass (scaled inertia)"));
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
    pub fn set_fe(&mut self, c: u32, part: FePart) {
        if let Some(comp) = self.p.comp_mut(c) {
            comp.fe = Some(part);
        }
    }
}

pub fn union(shape: Shape) -> Feature {
    Feature { op: BoolOp::Union, shape }
}
pub fn subtract(shape: Shape) -> Feature {
    Feature { op: BoolOp::Subtract, shape }
}
pub fn plane_area(name: &str, point: [f64; 3], normal: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Plane { point, normal, tol: 1e-6 }], surface_only: true }
}
pub fn near_area(name: &str, point: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Nearest { point }], surface_only: true }
}
pub fn box_area(name: &str, min: [f64; 3], max: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Box { min, max }], surface_only: true }
}
pub fn all_area(name: &str) -> Area {
    Area { name: name.into(), sel: vec![Selector::All], surface_only: false }
}
/// Solid box part [lo, hi] with areas.
pub fn solid_box(lo: [f64; 3], hi: [f64; 3], areas: Vec<Area>) -> FePart {
    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    FePart { dim: PartDim::Solid, features: vec![union(Shape::Box { center, size, rot: [0.0; 3] })], plane: Plane::default(), areas }
}
/// Line part along a polyline with end areas "end A" / "end B".
pub fn line(pts: Vec<[f64; 3]>, mut areas: Vec<Area>) -> FePart {
    let (a, z) = (pts[0], pts[pts.len() - 1]);
    let mut v = vec![near_area("end A", a), near_area("end B", z)];
    v.append(&mut areas);
    let shape = if pts.len() == 2 { Shape::Line { a, b: z } } else { Shape::Polyline { pts } };
    FePart { dim: PartDim::Line, features: vec![union(shape)], plane: Plane::default(), areas: v }
}
/// Planar shell from shapes in the XY plane.
pub fn shell(features: Vec<Feature>, areas: Vec<Area>) -> FePart {
    FePart { dim: PartDim::Shell, features, plane: Plane::default(), areas }
}

