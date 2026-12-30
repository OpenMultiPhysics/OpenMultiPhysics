//! 3D involute gear geometry, time-varying mesh stiffness, open analytical gear rating, and
//! coupled gear + electromagnetic NVH / Campbell order-tracking acoustics.
//!
//! * [`involute`] — 3D involute spur, helical, herringbone, and internal gear geometry,
//!   micro-geometry modifications (profile crowning, lead crowning, tip/root/end relief, helix slope
//!   / misalignment, backlash, tip/edge chamfers), Weber–Banaschek tooth & fillet foundation
//!   compliance, axial slice-method time-varying mesh stiffness $k_m(\theta)$, loaded static
//!   transmission error (STE), peak-to-peak transmission error (PPTE), face load distribution factor
//!   $K_{H\beta}$, and mesh/planetary feasibility diagnostics.
//! * [`mesh3d`] — Clean-room watertight 3D solid triangle mesh generators for external & internal
//!   cylindrical involute gears (spur, helical, herringbone, optional bore/hub/web/lightening holes),
//!   involute racks, and Tredgold straight/spiral bevel gears.
//! * [`iso6336`] — Open analytical tooth-root bending stress ($\sigma_F, S_F$ via Lewis / Heywood /
//!   Dolan–Broghamer geometry factors) and Hertzian flank contact stress ($\sigma_H, S_H$ via
//!   analytical zone, elasticity, contact-ratio, and helix factors), FZG Type-C back-to-back gear
//!   preset, and Palmgren–Miner fatigue life integration via [`crate::life`].
//! * [`nvh`] — Gear mesh + electromagnetic harmonic excitation through a structural modal FRF to
//!   Rayleigh radiated sound power, Campbell / order-tracking waterfall generation, and
//!   psychoacoustic sound-quality metrics via [`crate::psychoacoustics`].
//!
//! All quantities are in SI units: lengths [m], angles [rad], forces [N], torques [N·m],
//! stresses [Pa], stiffness [N/m], speeds [rad/s] (or [rpm] where explicitly suffixed `_rpm`),
//! frequencies [Hz], acoustic pressure [Pa], sound power [W].

pub mod involute;
pub mod iso6336;
pub mod mesh3d;
pub mod nvh;
