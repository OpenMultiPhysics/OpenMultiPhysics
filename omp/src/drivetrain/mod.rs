//! Off-highway terramechanics, robotics actuator co-design, and wind-drivetrain / bearing
//! White-Etching-Crack (WEC) reliability models:
//!
//! * [`excavation`] — McKyes–Ali (1977) 3D passive earthmoving wedge cutting force and
//!   bucket/blade dig-cycle energy accounting.
//! * [`actuator`] — Robotics reducer catalog (QDD, planetary, harmonic/strain-wave, cycloidal),
//!   reflected inertia, torsional backlash/compliance, bidirectional efficiency, and thermal
//!   continuous vs. peak motor derating envelope.
//! * [`wind_wec`] — IEC 61400-1 Kaimal turbulent wind PSD, Shinozuka multi-harmonic wind-speed
//!   synthesizer, and Kruhöffer–Loos WEC roller-sliding frictional energy density over grid-fault
//!   torque reversals linked to [`crate::bearing`] and [`crate::life`].

pub mod actuator;
pub mod excavation;
pub mod wind_wec;

pub use actuator::{
    ActuatorCycleSample, ActuatorCycleSummary, ActuatorReducer, MotorThermalModel, ReducerKind,
    simulate_actuator_duty_cycle,
};
pub use excavation::{
    BladeTool, DigCycleSample, DigCycleSummary, McKyesAliResult, SoilProps, mckyes_ali_3d_force,
    simulate_dig_cycle,
};
pub use wind_wec::{
    KaimalWindParams, WindSeries, WecContactSpec, WecSample, WecSummary,
    iec_turbulence_length_scale_m, kaimal_psd_u, kaimal_psd_v, kaimal_psd_w,
    simulate_wec_transient, synthesize_kaimal_wind,
};
