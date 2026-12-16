//! Control systems, signal processing, and sensor-feedback loop example models.

crate::demo_group! {
    ctl_cruise_control: "3D", "Control systems", "Cruise control - PID speed hold on a slope through a linear actuator", "";
    ctl_wired_cascade_and_wireless: "0D", "Control systems", "Wired control cascade and wireless bus - gain-scheduled thermal regulation", "", Advanced;
    ctl_fmu_actuator_lag: "0D", "Control systems", "FMU actuator lag - imported FMU in the signal graph (analytic check)", "";
    ctl_wasm_pi_thermal: "0D", "Control systems", "WASM PI controller - sandboxed user code in the signal graph (analytic check)", "";
    ctl_smith_predictor_dead_time: "0D", "Control systems", "Smith predictor for a dead-time process - state-space plant, transport delay and a plain PI loop (cases)", "";
    ctl_thermostat_relay_state_machine: "0D", "Control systems", "Thermostat limit cycle - hysteresis relay, state machine and indexed signal select", "";
    ctl_filter_types_dq0_roundtrip: "0D", "Control systems", "Signal filter types at 50 Hz and Clarke-Park round trip (amplitude- and power-invariant)", "";
    ctl_lookup_tables_extrapolation_cases: "0D", "Control systems", "Lookup tables 1D / 2D / 3D - exact multilinear interpolation, clamp versus linear extrapolation (cases)", "";
    ctl_math_operator_reference: "0D", "Control systems", "Signal math operators - twelve algebraic and transcendental blocks (analytic reference values)", "";
    ctl_signal_combiners_switch_conditions_trapezoidal_state_space: "0D", "Control systems", "Signal combiners, switch conditions and state-space methods (control test bench)", "";
    ctl_grid_pll_lvrt_dq0: "0D", "Control systems", "Three-phase grid SRF-PLL and dq0 transform under LVRT voltage sag", "";
    ctl_signal_loop_shaft_speed: "0D", "Control systems", "Signal loop on a shaft - sensor, gain and actuator close a speed loop", "", Simple;
    ctl_signal_loop_rc_current: "0D", "Control systems", "Signal loop on a current source - sensor, gain and actuator regulate an RC node", "", Simple;
    ctl_pid_tendon_payout_length: "3D", "Control systems", "Tendon length control - a PID drives the winch payout of a spatial tendon", "", Intermediate;
    sens_imu_gyro_damping_loop: "3D", "Control systems", "IMU gyroscope damping loop - a sensor on a rotor closes a torque loop", "", Intermediate;
    sens_gps_position_hold_loop: "3D", "Control systems", "GPS position hold - the east offset of a GPS receiver sets a force", "", Intermediate;
    sens_contact_force_regulation: "3D", "Control systems", "Contact force regulation - a force sensor and an integrator set a pushing force", "", Intermediate;
    ctl_swappable_fidelity_subasm: "0D", "Heat transfer", "Swappable-fidelity heatsink subassembly with lookup-table power schedule", "";
    ctl_pump_flow_cooling: "0D", "Heat transfer", "Liquid-cooled power electronics - PID pump speed with a load step", "";
    ctl_rom_wall_virtual_sensor: "0D", "Heat transfer", "Wall virtual sensor - ROM block estimates wall heat flows from two thermometers", "", Intermediate;
    ctl_pid_vhz_frequency_reference: "0D", "Electrical drives", "V/Hz drive with a speed PID - the PID output is the stator frequency reference", "", Intermediate;
    ctl_pid_dc_drive_speed_reference: "0D", "Electrical drives", "DC drive with an outer speed P controller on the drive reference", "", Intermediate;
}
