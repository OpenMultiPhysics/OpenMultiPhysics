//! Optimization, surrogate/PINN, Monte Carlo uncertainty, reliability, and calibration example models.

crate::demo_group! {
    mc_beam_stress_reliability: "1D", "FEA beams", "Cantilever beam reliability - FEA Monte Carlo and Sobol indices", "", Advanced;
    rel_cantilever_form_sorm: "1D", "FEA beams", "Cantilever reliability - FORM / SORM / ISPUD", "", Advanced;
    rf_cantilever_random_modulus: "1D", "FEA beams", "Cantilever with a random Young's modulus field (KL expansion)", "", Advanced;
    opt_spring_mass_tuning: "3D", "Springs", "Spring-mass tuning - natural frequency and settling time", "", Advanced;
    pinn_suspension_mc_uq: "3D", "Springs", "Quarter-car suspension ride UQ with a PINN surrogate", "", Advanced;
    mc_suspension_ride_uq: "3D", "Springs", "Quarter-car suspension ride UQ - correlated Monte Carlo and PCE surrogate", "", Advanced;
    opt_solenoid_force_mass: "0D+3D", "Mechanisms", "Solenoid actuator optimization - net plunger force versus mass", "", Advanced;
    opt_bouncing_ball_target: "3D", "Contact", "Bouncing ball launch velocity optimization - second-bounce target", "", Advanced;
    mc_friction_sliding_uq: "3D", "Contact", "Sliding block friction UQ - Monte Carlo stopping distance", "", Advanced;
    opt_robot_swingup_ilqr: "0D+3D", "Robotics", "2R articulated arm swing-up - Control-Limited iLQR (FF + PD)", "", Advanced;
    opt_quadruped_gait_trajopt: "0D+3D", "Robotics", "Quadruped leg gait - Hermite-Simpson direct collocation", "", Advanced;
    opt_quadrotor_waypoints: "0D+3D", "Robotics", "Quadrotor 3D waypoint tracking - PD gain optimization", "", Advanced;
    opt_spring_cage_crawler: "3D", "Robotics", "Tetrahedral spring-cage crawler - gait frequency and phase optimization", "", Advanced;
    pinn_rlc_filter_opt: "0D", "Electrical circuits", "RLC low-pass filter tuning with a PINN surrogate", "", Advanced;
    opt_ev_charger_dab: "0D", "Applications", "EV fast charger (75 kW DAB) - efficiency versus AC harmonics (Pareto)", "", Advanced;
    opt_sst_dab_design: "0D", "Applications", "SST EV DC fast charger - DAB turns ratio, inductance and frequency optimization (400 V pack)", "", Advanced;
    opt_sst_afe_filter: "0D", "Applications", "SST EV DC fast charger - AFE boost inductor and switching frequency (13.8 kV, Pareto)", "", Advanced;
    cal_thermal_rc_bench: "0D", "Heat transfer", "Calibration bench - thermal RC fitted to a measured temperature record", "", Advanced;
    pinn_heatsink_thermal_opt: "0D", "Heat transfer", "Heat sink sizing with a PINN surrogate - junction temperature versus area", "", Advanced;
    opt_thermal_adjoint_heatsink: "0D", "Heat transfer", "Thermal heatsink sizing with exact adjoint L-BFGS-B", "", Advanced;
    pino_heat_conduction_operator: "2D", "Heat transfer", "Parametric heat conduction - PINO neural operator ROM and super-resolution", "", Advanced;
    inverse_heat_wall_flux: "2D", "Heat transfer", "Inverse wall heat flux - steady conduction boundary estimation from interior sensors", "", Advanced;
    inverse_thermal_initial_cond: "2D", "Heat transfer", "Inverse thermal initial condition - transient mode reconstruction from interior sensors", "", Advanced;
    opt_cmos_inverter_delay_power: "0D", "Semiconductors", "Electro-thermal MOSFET inverter - switching delay versus power (Pareto)", "", Advanced;
    mc_tolerance_stackup_circuit_thermal: "0D", "Electrical circuits", "Electro-thermal tolerance stack-up - correlated Monte Carlo and Sobol indices", "", Advanced;
    mc_gas_blowdown_uncertainty: "0D", "Gas dynamics", "Gas tank blowdown - correlated Monte Carlo uncertainty and Sobol indices", "", Advanced;
    pinn_muffler_acoustic_opt: "1D", "Exhaust acoustics", "Expansion chamber muffler tuning with a PINN surrogate", "", Advanced;
    opt_gas_spark_timing: "0D+1D", "Engines", "Spark timing and mixture optimization - MBT under knock and pressure limits", "", Advanced;
    opt_nozzle_contour_shape: "1D", "Propulsion", "Rocket nozzle expansion ratio optimization at sea level", "", Advanced;
    opt_co2_heat_pump_cop: "0D", "Refrigeration", "Transcritical CO2 heat pump - optimal gas cooler pressure", "", Advanced;
    mc_heat_pump_cop_uq: "0D", "Refrigeration", "Transcritical CO2 heat pump - correlated Monte Carlo COP uncertainty", "", Advanced;
    opt_cfd_propeller_surrogate: "0D+3D", "Propellers and rotors", "Propeller blade and RPM optimization - GP surrogate screening", "", Advanced;
    opt_ev_battery_cold_plate_pareto: "0D", "Applications", "EV battery cold-plate cooling - peak cell temperature versus pumping power (Pareto)", "", Flagship;
    opt_sic_edrive_inverter_motor_pareto: "0D", "Applications", "800 V SiC drive - switching frequency and cooling: efficiency versus junction temperature", "", Flagship;
    opt_lidar_stop_athermal_adjoint: "3D", "Thermo-elastic", "LiDAR optical barrel athermalization - which alloy pair holds focus", "", Flagship;
    opt_fowt_spar_mooring_rdo: "0D+3D", "Applications", "Floating offshore wind spar and mooring - robust design optimization under wave uncertainty", "", Flagship;
    opt_formula_porpoising_suspension: "0D+3D", "Vehicle", "Ground-effect formula car - 3D LBM CFD suspension optimization against porpoising", "", Flagship;
    opt_formula_2d_aero_porpoising: "0D+2D", "Vehicle", "Ground-effect formula car (2D LBM) - floor, wing & suspension optimization against porpoising", "", Flagship;
}
