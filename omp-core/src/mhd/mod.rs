//! Liquid-metal magnetohydrodynamics (MHD) and general-purpose academic thermal-hydraulics.
//!
//! * [`hartmann`] — Thermophysical properties of liquid-metal and molten-salt coolants
//!   ($\text{PbLi}$, $\text{NaK-78}$, $\text{FLiBe}$), Hartmann ($Ha$), Stuart ($N$), and magnetic
//!   Reynolds ($Re_m$) numbers, exact 1D Hartmann channel law, Shercliff (1953) and Hunt (1965)
//!   analytical rectangular-duct series, 2D coupled $(u, b_x)$ sparse FVM duct solver (`faer`),
//!   Lorentz $\mathbf{J} \times \mathbf{B}$ force, and MHD Nusselt/CHT duct heat transfer.
//! * [`point_kinetics`] — General-purpose textbook 6-group delayed-neutron point kinetics
//!   (Duderstadt & Hamilton 1976; Keepin 1957) solved with implicit Backward Euler or L-stable
//!   ROS2, Inhour & prompt-jump verification, Doppler + coolant temperature feedback, open
//!   Wigner–Way / multi-exponential decay heat, and passive natural-circulation thermosyphon loop
//!   thermal-hydraulics (Todreas & Kazimi 2011).
//!
//! All quantities use SI units (m, s, K, Pa, kg, T, S/m, W, J).

pub mod comps;
pub mod hartmann;
pub mod point_kinetics;
pub use comps::{channel_notes, defs, specific_help, validate};

pub use hartmann::{
    MhdBlanketDuct, MhdBlanketResult, MhdDuct2dResult, MhdDuctSolver2d, MhdFluid, MhdFluidProps,
    hartmann_channel_exact, hartmann_number, hunt_1965_series_dpdx, magnetic_reynolds, mhd_nusselt_parallel_plates,
    shercliff_series_dpdx, stuart_number,
};
pub use point_kinetics::{
    DecayHeatCurve, DelayedGroup, KEEPIN_U235_6GROUP, PointKineticsParams, PointKineticsSolver, PointKineticsStep,
    ThermosyphonConfig, ThermosyphonLoop, ThermosyphonStep, inhour_omega, prompt_jump_ratio,
};
