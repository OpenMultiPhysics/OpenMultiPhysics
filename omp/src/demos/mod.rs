//! Example models: one file per example, registered in [`demos`]. Most are interfaces of the
//! Project Chrono demo programs (named in `Demo::chrono`) built from library components.

use crate::fe::ElemShape;
use crate::geom::{BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, MeshSpec, ParamNum, v2_num, v3_num};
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
    vehicle_launch: "0D", "Power-train", "Vehicle launch - engine, clutch, gearbox", "demo_CH_powertrain";
    torsional_modal: "0D", "Power-train", "Torsional vibration of a shaft line (modal)", "";
    planetary: "0D", "Power-train", "Planetary gear set with brake", "";
    shaft_gearbox: "0D+3D", "Power-train", "Gearbox reaction on a 3D housing", "demo_CH_powertrain";
    freewheel: "0D", "Power-train", "Freewheel (one-way clutch)", "";
    elastic_gear: "0D", "Power-train", "Elastic gear pair with compliant teeth", "";
    hydraulic_crane: "0D+3D", "Mechanisms", "Hydraulic crane (ChHydraulicActuator2)", "demo_MBS_hydraulic_crane";
    hydraulic_actuator: "0D+3D", "Mechanisms", "Hydraulic actuator lifting a mass", "demo_MBS_hydraulic_actuator";
    shaft_to_body: "0D+3D", "Power-train", "Motor to shaft line to flywheel on a 3D hinge", "";
    cantilever_modal: "1D", "Modal", "Cantilever beam modes (Chrono Modal)", "demo_MOD_analysis";
    modal_reduction: "1D", "Modal", "Craig-Bampton reduced beam (ChModalAssembly)", "demo_MOD_reduction";
    slewing_beam: "1D", "Modal", "Slewing flexible beam with modal reduction", "demo_MOD_slewing_beam";
    beam_pendulum: "1D", "FEA beams", "Flexible beam pendulum", "";
    beams_euler: "1D", "FEA beams", "Euler beams - L-frame under a tip load", "demo_FEA_beamsEuler";
    beams_iga: "1D", "FEA beams", "IGA Cosserat rod - curved beam", "demo_FEA_beamsIGA";
    beams_ancf: "1D", "FEA beams", "ANCF 3333 and 3243 beams", "demo_FEA_beamsANCF";
    beams_static: "1D", "FEA beams", "Timoshenko cantilever - static deflection", "demo_FEA_beams_static";
    mc_beam_stress_reliability: "1D", "FEA beams", "Cantilever beam reliability - FEA Monte Carlo and Sobol indices", "";
    beams_rotor: "1D", "FEA beams", "Rotating Timoshenko blade (rotor)", "demo_FEA_beams_rotor";
    cable_mass: "1D", "FEA beams", "Hanging cable with a mass", "demo_FEA_cables";
    cables_sparse_direct: "1D", "FEA beams", "Hanging cable with Pardiso MKL or Apple Accelerate", "demo_FEA_cablesMKL";
    ancf_slope_clamp: "1D", "FEA beams", "ANCF cables - clamped (slope) versus pinned", "demo_FEA_beams_constr";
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
    ctl_cruise_control: "3D", "Mechanisms", "Cruise control - PID speed hold on a slope through a linear actuator", "";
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
    opt_spring_mass_tuning: "3D", "Springs", "Spring-mass tuning - natural frequency and critical damping", "";
    vibration_absorber: "3D", "Frequency response", "Tuned vibration absorber (frequency response)", "";
    suspension: "3D", "Springs", "Quarter-car suspension over a bump", "demo_MBS_suspension";
    pinn_suspension_mc_uq: "3D", "Springs", "Quarter-car suspension ride UQ with a PINN surrogate", "";
    mc_suspension_ride_uq: "3D", "Springs", "Quarter-car suspension ride UQ - correlated Monte Carlo and PCE surrogate", "";
    imposed_motion: "3D", "Mechanisms", "Imposed motion from a CSV-like table", "demo_MBS_imposed_motion";
    earthquake: "3D", "Mechanisms", "Earthquake shaking of a frame", "demo_MBS_earthquake";
    opt_solenoid_force_mass: "0D+3D", "Mechanisms", "Solenoid actuator optimization - net plunger force versus mass", "";
    bouncing_balls: "3D", "Contact", "Bouncing balls (SMC contact)", "demo_MBS_collisionSMC";
    collision_nsc: "3D", "Contact", "Bouncing balls (NSC contact)", "demo_MBS_collisionNSC";
    feeder: "3D", "Contact", "Vibratory feeder - parts hop along a shaken tray", "";
    feeder_virtual: "3D", "Contact", "Vibratory feeder (ChFeeder, NSC)", "demo_MBS_feeder";
    robot_two_link_pd: "3D", "Robotics", "Two-link arm - PD control with gravity compensation", "";
    robot_scara: "3D", "Robotics", "SCARA robot pick and place", "";
    robot_arm6_pick_place: "0D+3D", "Robotics", "Six-axis robot pick and place (PMSM joint drives)", "";
    robot_delta: "3D", "Robotics", "Delta robot pick and place (parallelogram forearms)", "";
    robot_diff_drive: "0D+3D", "Robotics", "Differential-drive robot - PMSM wheel drives", "";
    bricks: "3D", "Contact", "Falling stack of bricks", "demo_MBS_bricks";
    friction: "3D", "Contact", "Rolling and sliding friction", "demo_MBS_friction";
    conveyor: "3D", "Contact", "Conveyor belt", "demo_MBS_conveyor";
    spinning_top: "3D", "Contact", "Spinning top", "demo_MBS_spinning_tops";
    particles_conveyor: "3D", "Contact", "Particle cloud poured on a sphere", "";
    granular_settling: "3D", "Contact", "Granular settling (Chrono Multicore)", "btest_MCORE_settling";
    lock_links: "3D", "Joints", "Brake, trajectory and actuator links (ChLinkLock)", "";
    block_modal: "3D", "FEA solids", "Elastic block modes", "";
    fea_basic: "3D", "FEA solids", "Tetrahedral beam under a static load", "demo_FEA_basic";
    fea_dynamics: "3D", "FEA solids", "Solid hit by a force pulse (Tetra 10)", "demo_FEA_dynamics";
    csg_bracket: "3D", "FEA solids", "Bracket from boolean primitives, graded tet mesh", "";
    hexa_ancf: "3D", "FEA solids", "ANCF 3813 brick cantilever", "demo_FEA_hexaANCF_3813";
    hexa20: "3D", "FEA solids", "Hexa 20 cantilever modes", "";
    hexa_ancf_plastic: "3D", "FEA solids", "Elastoplastic ANCF brick bar (J2, uniaxial pull)", "demo_FEA_hexaANCF_3813_9";
    tied_blocks: "3D", "FEA solids", "Tied non-matching meshes (node-to-face)", "";
    fea_contacts: "3D", "FEA solids", "FEA contacts - soft block and cable (SMC)", "demo_FEA_contacts_SMC";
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
    nami_scooter: "3D", "Applications", "Electric scooter over a bump - steering column loads (Nami Burn-E)", "nami_stem (Nami-Simulator)";
    app_wind_turbine: "0D", "Applications", "Wind turbine drivetrain with a grid-connected induction generator", "";
    app_elevator_hoist: "0D+3D", "Applications", "Elevator hoist - PMSM drive lifting a car one floor", "";
    app_washing_machine: "0D+3D", "Applications", "Washing machine spin cycle - unbalanced drum on a suspended tub", "";
    el_rc_step: "0D", "Electrical circuits", "RC step response (analytic check)", "";
    subassembly_rc_bank: "0D", "Electrical circuits", "Subassemblies - bank of three RC branches (analytic check)", "";
    el_rlc_step: "0D", "Electrical circuits", "RLC step response (underdamped)", "";
    el_rlc_ac: "0D", "Electrical circuits", "RLC filter - AC sweep (Bode, impedance)", "";
    pinn_rlc_filter_opt: "0D", "Electrical circuits", "RLC low-pass filter tuning with a PINN surrogate", "";
    el_buck: "0D", "Electrical circuits", "Buck converter with MOSFET and diode losses", "";
    el_boost: "0D", "Electrical circuits", "Boost converter", "";
    el_inverter_rl: "0D", "Electrical circuits", "Three-phase inverter with RL load", "";
    el_rectifier: "0D", "Electrical circuits", "Bridge rectifier with capacitor filter", "";
    el_ev_charger: "0D", "Electrical circuits", "EV DC fast charger - active front end and dual active bridge (150-1000 V)", "";
    el_ev_charger_step: "0D", "Electrical circuits", "EV DC fast charger - output voltage setpoint steps (150-1000 V)", "";
    opt_ev_charger_dab: "0D", "Electrical circuits", "EV fast charger (75 kW DAB) - efficiency versus AC harmonics (Pareto)", "";
    el_induction_vhz: "0D", "Electrical drives", "Induction motor V-Hz start-up", "";
    el_pmsm_foc: "0D+3D", "Electrical drives", "PMSM with FOC driving a Chrono flywheel", "";
    el_dc_motor_arm: "0D+3D", "Electrical drives", "DC motor lifting a Chrono arm (H-bridge, PI control)", "";
    el_pmsm_load_step: "0D", "Electrical drives", "PMSM speed control - load step and reversal", "";
    el_pmsm_torque_flywheel: "0D", "Electrical drives", "PMSM torque control accelerating a flywheel", "";
    el_pmsm_servo_arm: "0D+3D", "Electrical drives", "PMSM servo swinging a robot arm (speed profile)", "";
    el_pmsm_switching: "0D", "Electrical drives", "PMSM drive with a switching IGBT inverter (losses, Tj)", "";
    el_dc_reversing: "0D", "Electrical drives", "DC drive reversing with regenerative braking", "";
    el_dc_generator_brake: "0D", "Electrical drives", "DC generator braking a flywheel", "";
    el_induction_brake_load: "0D", "Electrical drives", "Induction motor V-Hz with a Chrono brake load", "";
    el_heater_selfheating: "0D", "Electrical circuits", "Resistive heaters - self-heating and cooling (heat transfer)", "";
    el_ntc_inrush: "0D", "Electrical circuits", "NTC inrush limiter - self-heating lowers the resistance", "";
    el_dc_motor_thermal: "0D", "Electrical drives", "DC motor winding heating under a duty cycle", "";
    el_induction_thermal: "0D", "Electrical drives", "Induction motor start-up - winding heating", "";
    th_resistor_heatsink: "0D", "Heat transfer", "Power resistor on a heat sink (conduction, convection, radiation)", "";
    pinn_heatsink_thermal_opt: "0D", "Heat transfer", "Heat sink sizing with a PINN surrogate - junction temperature versus area", "";
    th_fe_heatsink_plate: "0D+3D", "Heat transfer", "Resistor heating an FE heat-sink plate (lumped-FE coupling)", "";
    th_ev_cable_cooling: "0D", "Heat transfer", "Liquid-cooled EV charging cable - oil loop, pump, radiator, pin heating", "";
    el_ev_battery_thermal: "0D", "Heat transfer", "EV battery module - drive-cycle heating and PID-controlled liquid cooling", "";
    el_battery_runaway_propagation: "0D", "Reactive heat transfer", "Battery thermal runaway - internal short and cell-to-cell propagation", "";
    el_pv_offgrid: "0D", "Electrical circuits", "Off-grid PV system - module, LFP battery and load over a day", "";
    el_peltier_fridge: "0D", "Heat transfer", "Thermoelectric fridge with PID control, and an exhaust heat generator", "";
    th_room_thermostat: "0D", "Heat transfer", "Room heating with a thermostat over a winter day", "";
    ctl_pump_flow_cooling: "0D", "Heat transfer", "Liquid-cooled power electronics - PID pump speed with a load step", "";
    el_loudspeaker: "0D", "Electrical circuits", "Loudspeaker driver - impedance curve and Thiele-Small parameters", "";
    el_loudspeaker_radiation: "0D+3D", "Acoustics (WBM)", "Loudspeaker in a baffle - amplifier to radiated sound", "";
    el_sallen_key_ac: "0D", "Electrical circuits", "Sallen-Key active low-pass - AC sweep", "";
    el_bridge_dc: "0D", "Electrical circuits", "Wheatstone bridge and diode - DC operating point", "";
    el_cmos_inverter: "0D", "Semiconductors", "CMOS inverter - DC voltage transfer characteristic", "";
    el_cmos_logic_gates: "0D", "Semiconductors", "CMOS logic gates - truth table, propagation delay and rail current", "";
    el_ring_oscillator: "0D", "Semiconductors", "CMOS ring oscillator - 5-stage GHz limit cycle", "";
    el_sram_6t: "0D", "Semiconductors", "6T CMOS SRAM cell - read stability and write flip", "";
    el_cmos_adder_4bit: "0D", "Semiconductors", "4-bit CMOS ripple-carry adder (hierarchical subassemblies)", "";
    el_cmos_die_thermal: "0D+3D", "Semiconductors", "CMOS ring oscillator on 3D FE silicon die with CFD heatsink cooling", "";
    el_logic_gate_driver: "0D", "Semiconductors", "Mixed-signal gate driver - Schmitt, dead-time logic and BJT totem-pole", "";
    el_bjt_diff_pair: "0D", "Semiconductors", "BJT differential pair - tanh transfer and Bode response", "";
    opt_cmos_inverter_delay_power: "0D", "Semiconductors", "Electro-thermal MOSFET inverter - switching delay versus power (Pareto)", "";
    mc_tolerance_stackup_circuit_thermal: "0D", "Electrical circuits", "Electro-thermal tolerance stack-up - correlated Monte Carlo and Sobol indices", "";
    mag_c_core_reluctance: "0D", "Magnetics", "Saturable C-core with air gap (0D reluctance network)", "";
    mag_solenoid_actuator: "0D+3D", "Magnetics", "Solenoid actuator - plunger pull-in and 3D guide", "";
    mag_transformer_eddy: "2D", "Magnetics", "E-core transformer - skin depth and eddy-current loss (2D MQS)", "";
    mag_pm_dipole_force: "2D+3D", "Magnetics", "Permanent magnet dipole attraction (2D + 3D mechanics)", "";
    mag_induction_heating: "2D", "Magnetics", "Induction heating of a cylindrical billet (2D axi MQS)", "";
    mag_motor_torque_vib: "0D+2D+3D", "Magnetics", "SPM motor (4-pole, 6-slot) - sliding-band torque and vibro-acoustics", "";
    mag_helmholtz_3d: "3D", "Magnetics", "Helmholtz coil pair - uniform 3D axial field (scalar phi_r + Biot-Savart)", "";
    gas_shock_tube: "1D", "Gas dynamics", "Sod shock tube (exact Riemann solution)", "";
    gas_organ_pipe: "1D", "Gas dynamics", "Closed tube acoustic resonance (organ pipe)", "";
    gas_helmholtz: "0D+1D", "Gas dynamics", "Helmholtz resonator ringing", "";
    gas_blowdown: "0D", "Gas dynamics", "Tank blowdown through a choked orifice", "";
    mc_gas_blowdown_uncertainty: "0D", "Gas dynamics", "Gas tank blowdown - correlated Monte Carlo uncertainty and Sobol indices", "";
    gas_cv_ignition: "0D", "Combustion", "Constant-volume ignition (Cantera kinetics)", "";
    gas_muffler_tl: "1D", "Exhaust acoustics", "Expansion chamber muffler - transmission loss", "";
    pinn_muffler_acoustic_opt: "1D", "Exhaust acoustics", "Expansion chamber muffler tuning with a PINN surrogate", "";
    gas_exhaust_tl: "1D", "Exhaust acoustics", "Exhaust system - muffler, resonator, tail pipe noise", "";
    gas_engine_single: "0D+1D", "Engines", "Single-cylinder SI engine - gas exchange, combustion, exhaust noise", "";
    vt_ohv_pushrod: "0D", "Engines", "OHV pushrod valvetrain - valve float on a speed ramp", "";
    vt_desmodromic: "0D", "Engines", "Desmodromic valve versus spring valve - float on a speed ramp", "";
    vt_hydraulic_vva: "0D", "Engines", "Hydraulic lost-motion valve actuation - full lift and early closing", "";
    vt_engine_cylinder: "0D+1D", "Engines", "Single-cylinder SI engine with simulated valvetrain (cam-driven valve lift)", "";
    gas_engine_i4: "0D+1D", "Engines", "Inline-four engine - 4-into-1 exhaust manifold and muffler noise", "";
    gas_engine_i4_ecu: "0D+1D", "Engines", "Inline-four with ECU - throttle, port injection, spark plugs (tip-in and rev)", "";
    gas_engine_v8_ecu: "0D+1D", "Engines", "Cross-plane V8 with ECU - dual exhaust burble and throttle blip", "";
    gas_spark_sweep: "0D+1D", "Engines", "Spark timing sweep - MBT, peak pressure and knock (cases)", "";
    opt_gas_spark_timing: "0D+1D", "Engines", "Spark timing and mixture optimization - MBT under knock and pressure limits", "";
    gas_engine_3d: "0D+3D", "Engines", "Engine slider-crank in 3D - gas force on a Chrono piston", "";
    gas_hcci: "0D", "Engines", "HCCI engine with detailed Cantera chemistry", "";
    gas_engine_cooling: "0D+1D", "Engines", "Engine cooling system - cylinder wall heat, coolant loop and radiator", "";
    gas_turbojet: "0D+3D", "Propulsion", "Turbojet - compressor, combustor, turbine spool, thrust", "";
    gas_microturbine_genset: "0D+1D", "Propulsion", "Micro gas-turbine genset - spool-up, shaft power balance and electrical output", "";
    gas_rde: "1D", "Propulsion", "Rotating detonation engine (annular H2-air)", "";
    gas_pulse_detonation: "1D", "Propulsion", "Pulse detonation tube", "";
    rocket_nozzle: "1D", "Propulsion", "Rocket nozzle - H2-O2 bell, start-up, chemistry and shock position (cases)", "";
    opt_nozzle_contour_shape: "1D", "Propulsion", "Rocket nozzle expansion ratio optimization at sea level", "";
    rocket_nozzle_2d: "0D+2D", "Propulsion", "Rocket nozzle 2D axisymmetric - H2-O2 bell start-up with shifting-equilibrium chemistry", "";
    rocket_nozzle_gimbal_3d: "0D+3D", "Propulsion", "Gimballed rocket nozzle in 3D - side load from a cross flow", "";
    ref_fridge_r134a: "0D", "Refrigeration", "Household refrigerator (R-134a) - capillary tube, thermostat cycling", "";
    ref_co2_heat_pump: "0D", "Refrigeration", "Transcritical CO2 heat pump water heater - optimum gas cooler pressure (cases)", "";
    opt_co2_heat_pump_cop: "0D", "Refrigeration", "Transcritical CO2 heat pump - optimal gas cooler pressure", "";
    mc_heat_pump_cop_uq: "0D", "Refrigeration", "Transcritical CO2 heat pump - correlated Monte Carlo COP uncertainty", "";
    ref_cascade_freezer: "0D", "Refrigeration", "CO2 and R-134a cascade freezer - cold store pull-down", "";
    ref_cold_room: "0D", "Refrigeration", "Cold room at -20 C - R-134a condensing unit, pull-down and door openings", "";
    ref_ecompressor_ac: "0D", "Refrigeration", "Electric AC compressor - DC motor, shaft and R-134a cycle cooling a cabin", "";
    ref_heat_pump_pid: "0D", "Refrigeration", "Room air conditioner - PID variable speed versus on-off thermostat", "";
    cfd_cylinder_2d: "2D", "Flow past bodies", "Karman vortex street behind a cylinder (Re = 100)", "";
    cfd_cow: "3D", "Flow past bodies", "Aerodynamics of a cow - wind loads on a Holstein standing on the ground", "";
    cfd_sphere_d3q27_3d: "3D", "Flow past bodies", "Flow past a sphere (3D D3Q27, multi-subdomain)", "";
    cfd_dam_break_2d: "2D", "Free surface and particles", "2D dam break surge front (VOF free surface)", "";
    cfd_droplet_laplace_3d: "3D", "Free surface and particles", "3D droplet Laplace pressure jump (VOF surface tension)", "";
    cfd_particles_settling: "3D", "Free surface and particles", "Stokes settling of coupled particles (two-way drag)", "";
    cfd_viv_2d: "2D+3D", "Fluid–structure interaction", "Vortex-induced vibration of a spring-mounted cylinder", "";
    cfd_flag_2d: "1D+2D", "Fluid–structure interaction", "Flexible flag behind a cylinder (2D, detailed FSI)", "";
    cfd_flex_wing: "2D+3D", "Fluid–structure interaction", "Flexible wing (detailed FSI)", "";
    cfd_heated_cylinder_2d: "2D", "Convective heat transfer", "Heated cylinders in cross-flow - resolved vs. correlation heat transfer", "";
    cfd_natural_convection_2d: "2D", "Convective heat transfer", "Natural convection from heated cylinders - resolved vs. Churchill-Chu", "";
    cfd_fan_heatsink_3d: "0D+3D", "Convective heat transfer", "Fan-cooled heat sink in a duct (actuator-disk fan)", "";
    cfd_reactive_particles_2d: "0D+2D", "Reactive heat transfer", "Ignition of reactive particles in a hot gas stream (Semenov)", "";
    cfd_battery_runaway_2d: "0D+2D", "Reactive heat transfer", "Thermal runaway of air-cooled Li-ion cells after an internal short", "";
    cfd_chem_reactor_wall_3d: "0D+3D", "Reactive heat transfer", "Hydrogen-air stirred reactor with a flow-cooled shell (Cantera kinetics)", "";
    cfd_chem_combustor_hx_3d: "0D+3D", "Reactive heat transfer", "Methane combustor with a finned-tube flue-gas heat exchanger in a duct (Cantera)", "";
    cfd_chem_thermal_explosion_3d: "0D+3D", "Reactive heat transfer", "Thermal explosion of hydrogen-air in a heated vessel - the cooling flow decides ignition", "";
    cfd_chem_plug_flow_2d: "2D", "Reactive heat transfer", "Hydrogen oxidation in a hot-air channel - conversion vs. Damkohler number (reactions in the lattice)", "";
    cfd_propeller: "0D+3D", "Propellers and rotors", "Propeller thrust stand - thrust, torque, figure of merit, rotor noise (FW-H and wave based)", "";
    opt_cfd_propeller_surrogate: "0D+3D", "Propellers and rotors", "Propeller blade and RPM optimization - GP surrogate screening", "";
    cfd_drone: "0D+3D", "Propellers and rotors", "Electric quadcopter take-off - battery, ESCs, PMSMs, propellers, motor cooling", "";
    chem_flame_temperature: "0D", "Equilibrium", "Adiabatic flame temperature and equilibrium composition (CH4-air)", "";
    chem_air_dissociation: "0D", "Equilibrium", "Dissociation of air at high temperature", "";
    chem_thermo_properties: "0D", "Thermodynamic properties", "Thermodynamic properties of air - frozen and equilibrium", "";
    chem_transport_air: "0D", "Transport properties", "Transport properties of air versus temperature", "";
    chem_ignition_arrhenius: "0D", "Ignition", "Ignition delay versus temperature (Arrhenius plot)", "";
    chem_flame_speed: "0D", "Flames", "Laminar flame speed versus equivalence ratio", "";
    chem_reactor_h2: "0D", "Reactors", "Constant-pressure reactor - hydrogen-air auto-ignition", "";
    chem_reactor_cooled_shell: "0D", "Reactors", "Hydrogen-air reactor with a heat-sink shell - wall heat through the heat interface (Cantera)", "";
    @ wbm::wbm_radiation: "3D", "Acoustics (WBM)", "Sound radiated by a vibrating box (WBM)", "";
    @ wbm::wbm_example: "3D", "Acoustics (WBM)", "WBM acoustic model sweep (pulsating sphere)", "";
    @ wbm::wbm_cyl_rigid: "2D", "Acoustics (WBM)", "Rigid cylinder (exact reference)", "";
    @ wbm::wbm_cyl_soft: "2D", "Acoustics (WBM)", "Sound-soft cylinder (exact reference)", "";
    @ wbm::wbm_square_rigid: "2D", "Acoustics (WBM)", "Rigid square cylinder", "";
    @ wbm::wbm_two_cylinders: "2D", "Acoustics (WBM)", "Two rigid cylinders (multiple scattering)", "";
    @ wbm::wbm_resonator2d: "2D", "Acoustics (WBM)", "Helmholtz resonator scatterer", "";
    @ wbm::wbm_sonic_crystal: "2D", "Acoustics (WBM)", "Sonic crystal (3x3 rod array)", "";
    @ wbm::wbm_barrier: "2D", "Acoustics (WBM)", "Noise barrier with line source", "";
    @ wbm::wbm_bassreflex: "2D", "Acoustics (WBM)", "Bass-reflex loudspeaker (thesis sec. 6.4)", "";
    @ wbm::wbm_pulsating_cyl: "2D", "Acoustics (WBM)", "Pulsating cylinder (exact reference)", "";
    @ wbm::wbm_car2d: "2D", "Acoustics (WBM)", "2D car-like cavity (thesis sec. 4.3)", "";
    @ wbm::wbm_duct2d: "2D", "Acoustics (WBM)", "Anechoic duct (exact reference)", "";
    @ wbm::wbm_sphere_rigid: "3D", "Acoustics (WBM)", "Rigid sphere (exact reference)", "";
    @ wbm::wbm_sphere_soft: "3D", "Acoustics (WBM)", "Sound-soft sphere (exact reference)", "";
    @ wbm::wbm_cube_rigid: "3D", "Acoustics (WBM)", "Rigid cube", "";
    @ wbm::wbm_cube_source: "3D", "Acoustics (WBM)", "Monopole next to a rigid cube", "";
    @ wbm::wbm_pulsating_sphere: "3D", "Acoustics (WBM)", "Pulsating sphere (exact reference)", "";
    @ wbm::wbm_room: "3D", "Acoustics (WBM)", "Room with absorbing wall", "";
    @ wbm::wbm_two_rooms: "3D", "Acoustics (WBM)", "Two rooms coupled by a doorway", "";
    @ wbm::wbm_cavity3d: "3D", "Acoustics (WBM)", "Non-convex 3D cavity (thesis sec. 5.3)", "";
    @ wbm::wbm_c_shape: "2D", "Acoustics (WBM)", "C-shaped scatterer (Bergen sec. 4.3.2)", "";
    @ wbm::wbm_impedance_sphere: "3D", "Acoustics (WBM)", "Impedance sphere (exact, Bergen sec. 4.3.3)", "";
    @ wbm::wbm_ml_transparent: "2D+3D", "Acoustics (WBM)", "Cylinder + transparent level (exact, Bergen sec. 6.3.1)", "";
    @ wbm::wbm_ml_crystal: "2D+3D", "Acoustics (WBM)", "Sonic crystal - 5x5 rigid cylinders", "";
    @ wbm::wbm_ml_squares: "2D+3D", "Acoustics (WBM)", "Two square cylinders, one level each", "";
    @ wbm::wbm_ml_spheres: "2D+3D", "Acoustics (WBM)", "Three rigid spheres (3D)", "";
    @ wbm::wbm_piston_baffle: "2D+3D", "Acoustics (WBM)", "Piston in a rigid baffle (exact, Bergen sec. 5.2.1)", "";
    @ wbm::wbm_hemisphere_baffle: "2D+3D", "Acoustics (WBM)", "Hemisphere on a baffle (exact, Bergen sec. 5.2.2)", "";
    @ wbm::wbm_slit_baffle: "2D+3D", "Acoustics (WBM)", "Diffraction through a slit in a baffle (Bergen sec. 5.2.3)", "";
    @ wbm::wbm_outdoor_barrier: "2D+3D", "Acoustics (WBM)", "Outdoor noise barrier on rigid ground (Bergen sec. 5.2.4)", "";
    @ wbm::wbm_engine_block: "3D", "Acoustics (WBM)", "Engine block radiation", "";
    @ wbm::wbm_gearbox: "3D", "Acoustics (WBM)", "Ribbed gearbox housing", "";
    @ wbm::wbm_cats_eye: "3D", "Acoustics (WBM)", "Cat's eye scattering (Bergen sec. 4.3.4)", "";
    @ wbm::wbm_fe_sphere: "3D", "Acoustics (WBM)", "Rigid sphere via FE-WB (exact reference)", "";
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
                if matches!(k, "el_saturable_inductor" | "el_solenoid") {
                    set.insert(Physics::Magnetic);
                }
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

    /// Adds `asset` with explicit Step 2 mesh settings, binds it to `comp_id`, and returns the new asset ID.
    pub fn set_geom_mesh(&mut self, comp_id: u32, mut asset: GeometryAsset, shape: ElemShape, size: f64, min_size: f64, growth: f64) -> u32 {
        asset.mesh_spec = Some(MeshSpec { enabled: true, shape, size, min_size, growth, ..Default::default() });
        self.set_geom(comp_id, asset)
    }

    /// Updates Step 2 mesh sizing on the `GeometryAsset` currently bound to `comp_id`.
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

/// 3D solid box `[lo, hi]` with named interfaces and Step 2 mesh size.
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

/// 1D polyline part with `"end A"` and `"end B"` interfaces plus Step 2 mesh size.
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

/// 2D planar shell in the XY plane with named interfaces and Step 2 mesh size.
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
    let mut a = crate::geom::convert::box3d(name, center, size, rot);
    a.mesh_spec = None;
    a
}

pub fn sphere_asset(name: &str, center: [f64; 3], r: f64) -> GeometryAsset {
    let mut a = crate::geom::convert::sphere(name, center, r);
    a.mesh_spec = None;
    a
}

pub fn cyl_asset(name: &str, a: [f64; 3], b: [f64; 3], r: f64) -> GeometryAsset {
    let mut asset = crate::geom::convert::cylinder(name, a, b, r);
    asset.mesh_spec = None;
    asset
}

pub fn cone_asset(name: &str, a: [f64; 3], b: [f64; 3], ra: f64, rb: f64) -> GeometryAsset {
    let mut asset = crate::geom::convert::cone(name, a, b, ra, rb);
    asset.mesh_spec = None;
    asset
}

pub fn rect_asset(name: &str, center: [f64; 2], size: [f64; 2], angle: f64) -> GeometryAsset {
    let mut a = crate::geom::convert::rect2d(name, center, size, angle);
    a.mesh_spec = None;
    a
}

pub fn circle_asset(name: &str, center: [f64; 2], r: f64) -> GeometryAsset {
    let mut a = crate::geom::convert::circle2d(name, center, r);
    a.mesh_spec = None;
    a
}

pub fn poly_asset(name: &str, pts: Vec<[f64; 2]>) -> GeometryAsset {
    let mut a = crate::geom::convert::polygon2d(name, &pts);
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

