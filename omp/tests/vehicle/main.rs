//! Wheeled and tracked vehicles, tires and SCM terrain integration tests.

#[path = "../common/mod.rs"]
mod common;

mod driveline_ratios_and_grade_hold;
mod every_wheeled_model_settles_to_its_weight;
mod hmmwv_double_lane_change;
mod m113_acceleration;
mod marder_acceleration;
mod options_axle_parts;
mod options_chassis_steering;
mod options_models;
mod options_powertrain;
mod options_rig;
mod options_tire;
mod options_tracked;
mod tire_rig_force_curves;
mod vehicle_aero_drag;
mod vehicle_assembled_matches_template;
mod vehicle_chassis_payload_force_balance;
mod vehicle_external_shaft_drive;
mod vehicle_extra_channels;
mod vehicle_probe_keeps_collision_envelope;
mod vehicle_roll_pitch_on_slope;
mod vehicle_scm_sinkage;
mod vehicle_steady_cornering_and_braking;
mod vehicle_track_tension;
mod vehicle_tracked_chassis_payload;
