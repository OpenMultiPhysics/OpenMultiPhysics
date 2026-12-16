//! Soft robotics, elastomeric pneumatic actuators, superelastic Nitinol (SMA),
//! and pulsatile arterial fluid-structure interaction (FSI).

pub mod cavity_link;
pub mod nitinol;
pub mod pneumatic_cavity;
pub mod pulsatile_fsi;
pub use cavity_link::{PneumaticCavityDriver, PneumaticCavityState, channel_notes, defs, specific_help, validate};

pub use nitinol::{NitinolParams, NitinolState, NitinolStent, StentForceSample, step_nitinol_1d};
pub use pneumatic_cavity::{
    HyperelasticModel, PneumaticBendingActuator, PneumaticEquilibrium, PneumaticTransientTrace,
};
pub use pulsatile_fsi::{ArterialSegmentFsi, FsiCycleResult, WindkesselParams, WomersleyHarmonic, womersley_harmonic};
