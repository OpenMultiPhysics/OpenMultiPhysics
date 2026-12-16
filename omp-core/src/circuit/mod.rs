//! Electrical circuits, power electronics and electric drives.
//!
//! A pure-Rust circuit engine (modified nodal analysis with implicit time integration, PESLite-style
//! piecewise-linear switches, Newton for nonlinear devices, DC operating point and AC sweep),
//! datasheet-style power semiconductor models with losses and junction temperature
//! (transistordatabase), motor / converter / controller models for drives (motulator), and the
//! glue to the model map: component definitions (`el_*`), connectivity → circuit nodes, model
//! checks, result channels and the electro-mechanical co-simulation with Chrono shafts.

pub mod calc;
pub mod cells;
pub mod control;
pub mod defs;
pub mod devices;
pub mod docs;
pub mod engine;
pub mod linalg;
pub mod link;
pub mod logic;
pub mod machines;
pub mod params;
pub mod piezo;
pub mod semi;
pub mod stdcells;
pub mod thermal;
pub mod viz;
pub mod waveform;

pub use defs::{defs, is_circuit, notes};
pub use docs::{channel_notes, specific_help};
pub use link::validate;

/// Result channel behind a circuit component's `Domain::Signal` output interface, for wired
/// `ctl_*` control blocks (`SignalGraph`).
pub fn signal_channel(kind: &str, interface: &str) -> Option<&'static str> {
    match (kind, interface) {
        ("el_adc", "sig_out") => Some("word"),
        ("el_solenoid", "sense") => Some("position"),
        _ => None,
    }
}
