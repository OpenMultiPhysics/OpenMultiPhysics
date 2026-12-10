//! Analytic and numerical verification tests for continuum RF waveguide PML/S-parameters,
//! SIMP topology optimization, STOP structural-thermal-optical performance, soft robotics &
//! arterial FSI, civilian Johnson-Cook impact & tube crush, positive-displacement compressors,
//! Theodorsen aeroelastic flutter, and the 9 new example models.

#[path = "../common/mod.rs"]
mod common;

mod demos_validation;
mod impact_jc_taylor_crush;
mod rf_waveguide_pml_fabry_perot;
mod simp_topopt_mbb;
mod soft_pneumatic_nitinol_fsi;
mod stop_optics_zernike_mtf;
mod turbo_compressor_flutter;
