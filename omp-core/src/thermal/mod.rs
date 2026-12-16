//! Thermal network, radiation, phase-change materials, psychrometrics, and DELPHI thermal models.

pub mod delphi_dc;
pub mod docs;
pub mod net;
pub mod params;
pub mod pcm;
pub mod psychro;
pub mod radiation;

pub use docs::{channel_notes, specific_help};

use crate::comp_def::CompDef;
use crate::issue::Issue;
use crate::model::Project;

/// All component library definitions contributed by the thermal domain (`thermal_net`, `delphi_dc`,
/// and `radiation` S2S enclosures).
pub fn all_defs() -> Vec<CompDef> {
    let mut v = net::defs();
    v.extend(delphi_dc::delphi_defs());
    v.extend(radiation::s2s_defs());
    v
}

/// Alias of [`all_defs`] matching the standard domain-registry hook name.
pub fn defs() -> Vec<CompDef> {
    all_defs()
}

/// Unified model validation hook for the thermal domain (lumped thermal network, DELPHI compact
/// models, and S2S radiation enclosures).
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    net::validate(p, out);
    delphi_dc::validate_delphi(p, out);
    radiation::validate_s2s(p, out);
}
