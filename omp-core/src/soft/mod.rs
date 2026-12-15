//! Soft robotics, elastomeric pneumatic actuators, superelastic Nitinol (SMA),
//! and pulsatile arterial fluid-structure interaction (FSI).

pub mod nitinol;
pub mod pneumatic_cavity;
pub mod pulsatile_fsi;
pub mod cavity_link;
pub use cavity_link::{PneumaticCavityDriver, PneumaticCavityState};

pub use nitinol::{NitinolParams, NitinolState, NitinolStent, StentForceSample, step_nitinol_1d};
pub use pneumatic_cavity::{
    HyperelasticModel, PneumaticBendingActuator, PneumaticEquilibrium, PneumaticTransientTrace,
};
pub use pulsatile_fsi::{
    ArterialSegmentFsi, FsiCycleResult, WindkesselParams, WomersleyHarmonic, womersley_harmonic,
};
