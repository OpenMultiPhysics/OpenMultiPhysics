//! Civilian automotive / EV crashworthiness, Johnson-Cook viscoplasticity,
//! Taylor anvil calibration, and Abramowicz-Jones progressive axial tube crush.

pub mod crush;
pub mod johnson_cook;

pub use crush::{
    CrashSledConfig, CrashTubeGeometry, CrushSimulationResult, TaylorImpactConfig, TaylorImpactResult,
    abramowicz_jones_square_mean_force, circular_tube_mean_force, simulate_crash_tube_impact,
    simulate_taylor_anvil_impact,
};
pub use johnson_cook::{
    JcState1d, JcState3d, JcUniaxialTrace, JohnsonCookParams, simulate_adiabatic_uniaxial_jc, step_jc_3d,
    step_jc_uniaxial,
};
