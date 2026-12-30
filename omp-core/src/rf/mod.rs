//! High-frequency RF & microwave electromagnetics and multiphysics coupling engine (`omp-core::rf`).
//!
//! Pure-Rust full-wave frequency-domain, time-domain, integral-equation, asymptotic, and
//! transmission-line solvers in SI units under the $e^{+j\omega t}$ phasor convention:
//!
//! * [`materials`] — Complex permittivity/permeability models (constant loss tangent, multi-pole
//!   Debye, Drude, Lorentz, causal Djordjevic–Sarkar, Kaatze temperature-dependent water, diagonal
//!   anisotropy, gyrotropic ferrite Polder tensor), Leontovich surface impedance (IBC) with
//!   Hammerstad–Bekkadal surface roughness, and thin-sheet Transition Boundary Conditions (TBC).
//! * [`fem3d`] — 3D $H(\text{curl})$ first-order Nédélec edge-element curl-curl FEM (`Tet4`),
//!   gradient-deflated cavity eigenfrequency & lossy IBC/dielectric $Q$-factor solver, 3D UPML,
//!   wave & lumped ports, and Slater thermo-elastic cavity detuning.
//! * [`fdtd`] — 3D & 1D explicit Yee-grid FDTD with Convolutional PML (CPML), dispersive ADE
//!   (Debye/Drude/Lorentz), PEC thin sheets, lumped RLC/diode elements, live Norton circuit
//!   co-simulation port hooks, wideband single-pulse FFT S-parameters, and 3D NTFF patterns.
//! * [`fem2d`] — 2D Bloch–Floquet periodic unit-cell FEM (oblique incidence, TBC/IBC/UPML),
//!   2D scattered-field FEM + Stratton–Chu echo width, and 2.5D Lee–Sun–Cendes vector
//!   cross-section boundary-mode eigensolver.
//! * [`dgtd`] — 2D Nodal Discontinuous Galerkin Time-Domain (DG-TD) Maxwell solver on unstructured
//!   triangles with exact Rankine–Hugoniot upwind flux and 5-stage LSERK4 time stepping.
//! * [`farfield_bem`] — 3D Stratton–Chu far-field transform, Jones vector / Stokes / axial-ratio
//!   polarization, exact 3D PEC sphere & 2D cylinder Mie series, 3D Physical Optics (Gordon)
//!   asymptotic RCS, 2D open-region EFIE/CFIE BEM, and 3D thin-wire Galerkin MoM antennas/arrays.
//! * [`network`] — Arbitrary $N$-port $S/Y/Z/\text{ABCD}$ algebra, Smith chart, Touchstone
//!   v1.1/v2.0 `.sNp` parser & formatter, Loewner-AAA Adaptive Frequency Sweep (AFS), Vector
//!   Fitting with passivity enforcement & SPICE `.subckt` synthesis, and microwave circuit solvers.
//! * [`tline`] — 2D cross-section transmission line parameter extractor (coax analytic & 2D FEM,
//!   microstrip, stripline, CPW, twin-lead), 1D frequency-domain multi-section lines, and 1D
//!   transient Bergeron Method-of-Characteristics & Telegrapher FDTD lines.
//! * [`multiphysics`] — Two-way coupled 1D/2D microwave dielectric heating with PID control,
//!   3D RF–thermal–structural cavity detuning, harmonic circuit matching, and live transient
//!   Bergeron/FDTD circuit co-simulation.
//! * [`comps`] — Model-map components (`rf_cavity_3d`, `rf_fdtd_3d`, `rf_em_2d`, `rf_antenna`,
//!   `rf_tline`, `rf_microwave_heating`) wired into OpenMultiPhysics's domain registry.

pub mod comps;
pub mod dgtd;
pub mod farfield_bem;
pub mod fdtd;
pub mod fem2d;
pub mod fem3d;
pub mod materials;
pub mod multiphysics;
pub mod network;
pub mod tline;

pub use comps::{
    KINDS, RF_ANTENNA, RF_CAVITY_3D, RF_EM_2D, RF_FDTD_3D, RF_MICROWAVE_HEATING, RF_TLINE, channel_notes, defs,
    has_rf, import_only_desc, is_rf, physics, rf_only, run, run_standalone, specific_help, standalone_run, validate,
};
pub use materials::{C0, EPS0, ETA0, MU0, RfMaterial, RfPreset};
