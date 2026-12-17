//! Lumped aerodynamic rotor components (`wind_rotor`).
//!
//! Computes actuator-disk / BEM-style rotor power, torque, and thrust from clean-room open
//! horizontal-axis wind turbine $C_p(\lambda,\beta)$ and $C_t(\lambda,\beta)$ laws (Heier 1998;
//! Slootweg, Polinder & Kling 2003; Burton et al. 2011) or user lookup tables, coupled two-way
//! to Chrono shafts (`shaft`), 3D rigid nacelle bodies (`nacelle`, giving true aerodynamic
//! thrust damping $-\rho A C_t v_{\mathrm{rel}}$), and blade-pitch control signals (`pitch`).

pub mod wind_rotor;

pub use wind_rotor::{
    AeroRt, CP_MODELS, KIND, WindRotorParams, channel_notes, cp_ct_heier_slootweg, defs, eval_wind_rotor, is_aero,
    specific_help, validate,
};
