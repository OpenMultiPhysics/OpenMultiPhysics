//! High-frequency RF & microwave electromagnetics and multiphysics validation tests
//! (3D H(curl) FEM, 3D/1D Yee FDTD + CPML + ADE, 2D Floquet/Scattered/2.5D Boundary-Mode FEM,
//! 2D LSERK4 DG-TD, 3D Wire MoM / Physical Optics / 2D CFIE BEM / Mie series, transmission lines,
//! multi-port networks / Touchstone / Loewner-AAA AFS / Vector Fitting, and RF-thermal-circuit
//! multiphysics + component dropdown coverage).

#[path = "../common/mod.rs"]
mod common;

mod rf_antenna_mom_bem_po_farfield;
mod rf_cavity_eigenmodes_and_q;
mod rf_dgtd_and_2d_floquet;
mod rf_fdtd_wideband_and_cpml;
mod rf_multiphysics_and_components;
mod rf_tline_network_touchstone_vf;
