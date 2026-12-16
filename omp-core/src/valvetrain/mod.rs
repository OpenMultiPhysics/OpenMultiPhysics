//! Valvetrain dynamics (`vt_*` components): cams with generated or tabulated lift profiles, tappets, pushrods, rocker
//! arms, desmodromic closing arms, hydraulic lost-motion links, valve springs, poppet valves and camless
//! electro-hydraulic actuators, as a lumped-parameter model of masses, stiffnesses and unilateral contacts along the
//! motion chain from the cam to the valve. The camshaft is a prescribed lift over its angle (driven by a speed
//! function or a Chrono shaft that the valve forces load with the cam torque); the valve lift can drive the flow
//! area of the valves of an engine cylinder (`gas_cylinder`).
//!
//! * [`cam`]: cam profile generation (polynomial, polydyne, cycloidal, harmonic, tables), contact geometry checks, Hertz stress.
//! * [`engine`]: the dynamic model (nodes, contact links, hydraulic chambers, actuators, time integration, diagnostics).
//! * [`defs`]: component definitions.
//! * [`viz`]: drawing of the cams, followers, springs and valves in the 3D animation viewer.
//! * [`link`]: building the model from the components and their wiring, co-simulation with Chrono shafts and the gas
//!   network, result channels, metrics and curves.

pub mod cam;
pub mod defs;
pub mod engine;
pub mod link;
pub mod viz;

pub use defs::{channel_notes, defs, is_vt, notes, specific_help};
pub use link::validate;
