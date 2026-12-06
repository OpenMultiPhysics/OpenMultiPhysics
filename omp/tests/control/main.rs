//! Control systems (PID, cascades, cut-off and actuators) integration tests.

#[path = "../common/mod.rs"]
mod common;

mod control_cascade_order_independent;
mod control_log_reaches_run_log;
mod control_output_sampled_at_t0;
mod control_pid_bias_derivative_shaft_speed;
mod control_pid_circuit_source_direct_reverse;
mod control_pid_convection_at_maximum;
mod control_pid_convection_film_coefficient;
mod control_pid_cruise_control_slope;
mod control_pid_cutoff_direct_action_heater;
mod control_pid_cutoff_hold_minimum;
mod control_pid_cutoff_integral_centres_cycle;
mod control_pid_cutoff_min_on_off_times;
mod control_pid_cutoff_relay_period;
mod control_pid_drive_reference;
mod control_pid_gas_orifice;
mod control_pid_linear_actuator_cruise;
mod control_pid_motor_target_check;
mod control_pid_pump_speed_cooling;
mod control_pid_ref_valve_superheat;
mod control_pid_rotary_motor_servo;
mod control_pid_sampling_time_zero_order_hold;
mod control_pid_speed_integral_antiwindup;
mod control_pid_speed_p_steady_state_error;
mod control_pid_thermal;
mod control_sampling_time_warning;
