//! Bearing force elements between two bodies (shaft / inner ring on A, housing / outer ring on B):
//! force laws in Rust, applied by Chrono as a body–body load with a numerical Jacobian.
//!
//! * [`rolling`] — 5-DOF rolling-element bearing: Hertzian ball (point) or roller (line) contacts
//!   summed over the elements, clearance, contact angle, load zone, cage motion (Jones, Harris,
//!   Lim–Singh); load-distribution checks against Stribeck / Sjövall
//! * [`journal`] — hydrodynamic journal bearing: Ocvirk short bearing (π-film) or a finite-length
//!   Reynolds solution, dynamic film force, stiffness / damping coefficients, Sommerfeld number,
//!   friction torque
//! * [`ehd`] — Hamrock–Dowson / Pan–Hamrock elastohydrodynamic film thickness
//! * [`law`] — the body–body force-law interface and its C callback for the bridge
//! * [`comp`] — the `bearing_rolling` and `bearing_journal` components (library entries, model
//!   checks, construction of the law from the attributes)
//!
//! The rolling bearing reports the radial / axial load and the speed, the inputs of the ISO 281
//! life monitor (`ctl_life_bearing`, [`crate::life::bearing`]).

pub mod comp;
pub mod ehd;
pub mod journal;
pub mod law;
pub mod rolling;

pub use comp::{KINDS, channel_notes, defs, is_bearing, law_from_params, specific_help, validate};
pub use law::{BodyLaw, RelState};
