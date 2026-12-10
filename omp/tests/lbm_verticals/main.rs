//! Vertical LBM & CFD FSI physics validation tests (`MHD` Hartmann channel flow, `DEP_FIELD`
//! Stokes dielectrophoretic particle drift, rotating lobe/scroll IBM pocket `p-V` work, and
//! aero-elastic flutter damping ratio extraction).

#[path = "../common/mod.rs"]
mod common;

mod lbm_dep_particle_drift;
mod lbm_hartmann_mhd;
mod pd_flutter_indicator_and_damping;
