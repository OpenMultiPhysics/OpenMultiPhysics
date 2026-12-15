//! Biomedical devices, microfluidics, and pharmaceutical bioprocess models:
//!
//! * [`dep`] — Dielectrophoresis (DEP) single-shell biological cell Clausius–Mossotti spectrum,
//!   crossover frequencies, and microfluidic particle-sorting trajectories.
//! * [`bioheat`] — Pennes (1948) bioheat transfer equation in planar, cylindrical, and spherical
//!   tissues with analytical steady solutions and Sapareto–Dewey (1984) CEM43 thermal dose.
//! * [`bioreactor`] — Stirred baffled bioreactor hydrodynamics (Nagata/Rushton power number,
//!   Kolmogorov microscale, $\theta_{95}$ blend time, van 't Riet 1979 $k_L a$) and jacket CHT balance.

pub mod bioheat;
pub mod bioreactor;
pub mod dep;

pub use bioheat::{
    BioheatBc, BioheatMaterial, BioheatProblem, BioheatResult, TissueGeometry,
    compute_cem43_minutes, solve_bioheat_transient, steady_cylindrical_analytical,
    steady_planar_analytical, steady_spherical_analytical,
};
pub use bioreactor::{
    BioreactorChtSample, BioreactorHydroMetrics, BioreactorSpec, ImpellerType, MediaCoalescence,
    evaluate_bioreactor_steady, power_number_baffled, simulate_bioreactor_cht,
};
pub use dep::{
    DepMedium, DepParticle, DepTrajectoryPoint, EPS0, clausius_mossotti,
    crossover_frequencies_hz, dep_force, simulate_dep_trajectory, uniform_grad_analytical_y,
};
