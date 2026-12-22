//! Hydraulic networks, valves, cooling loops, and pipe transient example models.

crate::demo_group! {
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
    hyd_hydro_plant_penstock_governor: "0D", "Hydraulics", "Hydro power plant - penstock water hammer, surge shaft and turbine governor (load rejection and acceptance cases)", "", Advanced;
    hyd_piezo_injector: "0D", "Hydraulics", "Piezo injector - stack actuator lifting the needle of a 1600 bar nozzle", "", Advanced;
    hyd_injector_cylinder: "0D", "Engines", "Injector into an engine cylinder - liquid fuel line coupled to the cylinder charge", "", Advanced;
    smr_passive_decay_heat_loop: "0D+1D", "Hydraulics", "Passive natural-circulation thermosyphon - point kinetics and decay-heat removal loop", "";
    th_point_kinetics_fluid_feedback: "0D+2D", "Hydraulics", "Point kinetics thermosyphon with wired fluid domain - coolant buoyancy feedback (cases)", "";
    hyd_static_cold_plate_heated_node: "0D", "Hydraulics", "Static cooling loop - pump, pipe and cold plate on a heated thermal node", "";
}
