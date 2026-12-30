//! Model-map components for high-frequency RF and microwave electromagnetics:
//!
//! | Kind | Physics core | Outputs |
//! |---|---|---|
//! | `rf_cavity_3d` | 3D $H(\text{curl})$ Nédélec FEM cavity eigenmodes, driven waveguide AFS & Slater thermal detuning ([`super::fem3d`], [`super::network`], [`super::multiphysics`]) | `resonant frequency`, `quality factor Q`, `|S11| (dB)`, `|S21| (dB)`, `df/dT sensitivity`, `temperature (K)`, `frequency shift (Hz)` |
//! | `rf_fdtd_3d` | 3D explicit Yee FDTD with CFS-CPML, ADE dispersion, NTFF & circuit port co-sim ([`super::fdtd`], [`super::multiphysics`]) | wideband `|S11| (dB)`, `|S21| (dB)`, `E/H-plane directivity (dBi)`, `port voltage (V)`, `delivered energy` |
//! | `rf_em_2d` | 2D Bloch–Floquet periodic FEM, scattered-field RCS, 2.5D boundary mode analysis & LSERK4 DG-TD ([`super::fem2d`], [`super::dgtd`]) | `|R0|`, `|T0|`, `absorption`, `monostatic echo width`, `dominant n_eff`, `DG peak frequency`, 2D field viz |
//! | `rf_antenna` | 3D thin-wire MoM, 3D Physical Optics RCS, 2D CFIE BEM, exact Mie sphere & L-section matching ([`super::farfield_bem`], [`super::multiphysics`]) | `Re/Im(Z_in)`, `|S11|`, `matched |S11|`, `peak directivity`, `realized gain`, `HPBW`, `monostatic RCS` |
//! | `rf_tline` | 2D cross-section RLGC (TLP), 1D FD line (TL), Bergeron/FDTD transient (TLT), Wilkinson / branch-line / $\lambda/4$ & rectifier co-sim ([`super::tline`], [`super::network`], [`super::multiphysics`]) | `Z0`, `eps_eff`, `attenuation`, `R/L/G/C`, `|S11|`, `|S21|`, `|S23|`, `V_in`, `V_load`, `DC output voltage`, SPICE `.subckt` |
//! | `rf_microwave_heating` | Two-way coupled EM-thermal microwave heating (1D stratified slab & 2D $\text{TE}_{10}$ waveguide) with PID power control ([`super::multiphysics`]) | `T_max (K)`, `T_mean (K)`, `P_in (W)`, `P_abs (W)`, `|S11| (dB)`, `energy balance error`, final temperature profile / 2D field |
//!
//! # Governing equations (SI units, $e^{+j\omega t}$ phasor convention)
//!
//! * **3D $H(\text{curl})$ Vector Helmholtz & Cavity Eigenmodes (`rf_cavity_3d`)** — Jin (2014) Ch. 8–9;
//!   Pozar (2011) Ch. 6; Slater (1946):
//!   $$\nabla \times \left(\overline{\overline{\mu}}_r^{-1} \nabla \times \mathbf{E}\right) - k_0^2 \overline{\overline{\varepsilon}}_r \mathbf{E} = -j \omega \mu_0 \mathbf{J}, \qquad
//!     Q_c = \frac{\omega_0 (W_e + W_m)}{\frac{1}{2}\iint R_s |\mathbf{H}_t|^2\,dS}, \qquad
//!     \frac{\Delta f}{f_0} = \frac{\iiint_{\Delta V}(\mu |\mathbf{H}|^2 - \varepsilon |\mathbf{E}|^2)\,dV}{4 W_{\text{tot}}}.$$
//! * **3D Explicit Yee FDTD with CFS-CPML & ADE Dispersion (`rf_fdtd_3d`)** — Taflove & Hagness (2005);
//!   Roden & Gedney (2000); Luebbers et al. (1991):
//!   $$\varepsilon \frac{\partial \mathbf{E}}{\partial t} + \sigma \mathbf{E} + \sum_p \frac{\partial \mathbf{P}_p}{\partial t} = \nabla \times \mathbf{H}, \qquad
//!     \mu \frac{\partial \mathbf{H}}{\partial t} = -\nabla \times \mathbf{E}.$$
//! * **2D Periodic Floquet, Scattered-Field, 2.5D Modes & DG-TD (`rf_em_2d`)** — Jin (2014) §8.2, §9;
//!   Lee, Sun & Cendes (1991); Hesthaven & Warburton (2008):
//!   Bloch–Floquet $u(x, y + P_y) = u(x, y)e^{-j k_y P_y}$, mixed Nédélec + $P_1$ cross-section
//!   eigenproblem $-A_{tt}\mathbf{e}_t = \beta^2 (B_{tt}\mathbf{e}_t + B_{tz} e_z)$, and upwind
//!   Rankine–Hugoniot DG-TD stepped with 5-stage 4th-order LSERK4.
//! * **Antenna MoM, Physical Optics, CFIE BEM & Mie (`rf_antenna`)** — Balanis (2005); Harrington (2001);
//!   Gordon (1975); Bohren & Huffman (1983):
//!   Thin-wire Pocklington EFIE with rooftop basis functions, PO surface current
//!   $\mathbf{J}_{\text{PO}} = 2\hat{\mathbf{n}}\times\mathbf{H}_{\text{inc}}$ on illuminated facets,
//!   and L-section conjugate impedance matching (Pozar 2011, §5.1).
//! * **Transmission Lines & Multi-Port RF Networks (`rf_tline`)** — Paul (2008); Pozar (2011) Ch. 2, 5, 7;
//!   Hammerstad & Jensen (1980); Gustavsen & Semlyen (1999):
//!   Telegrapher equations $\partial_z V = -(R + L\partial_t) I$, $\partial_z I = -(G + C\partial_t) V$,
//!   exact ABCD cascades, Bergeron characteristic method, and passive Vector-Fit SPICE synthesis.
//! * **Two-Way Coupled Microwave Heating (`rf_microwave_heating`)** — Kaatze (1989); Gabriel et al. (1996);
//!   Metaxas & Meredith (1983):
//!   $$\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k_{\text{th}}\nabla T) + Q_{\text{rf}}(T), \qquad
//!     Q_{\text{rf}}(T) = \frac{1}{2}\omega \varepsilon_0 \varepsilon''_{\text{eff}}(f, T)|\mathbf{E}(T)|^2,$$
//!   with Robin convection $h(T - T_\infty)$ and Stefan–Boltzmann radiation $\varepsilon\sigma_{\text{SB}}(T^4 - T_\infty^4)$.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

use num_complex::Complex64 as C64;

use super::dgtd::{run_dgtd_cavity_mode, run_dgtd_dielectric_pulse};
use super::farfield_bem::{
    Bem2dConfig, bem_contour_circle, bem_contour_strip, mie_pec_sphere_monostatic_rcs, mie_pec_sphere_rcs, po_cylinder,
    po_flat_plate, po_sphere, solve_bem_2d_pec_cylinder, solve_po_scattering, solve_wire_mom, wire_dipole_config,
    wire_linear_array_config, wire_monopole_config,
};
use super::fdtd::{
    AdePole, Fdtd1dSlabConfig, FdtdAxis, FdtdBoundaries, FdtdBoundary, FdtdMaterial, Waveform,
    run_fdtd_1d_dispersive_slab, run_fdtd_cavity_resonance, run_fdtd_patch_antenna_with_options,
    run_fdtd_waveguide_wideband,
};
use super::fem2d::{
    BoundaryModeConfig, FloquetBacking, FloquetConfig, FloquetInclusion, Scattered2dConfig, Scatterer2d,
    ScattererMaterial, TbcSheetKind, TbcSheetSpec, pec_cylinder_echo_width, solve_boundary_modes_2d, solve_floquet_2d,
    solve_scattered_2d,
};
use super::fem3d::{
    CavityOptions, DrivenOptions, FACE_CYL_BOTTOM, FACE_CYL_TOP, FACE_CYL_WALL, FACE_SPHERE_SHELL, FACE_X_MAX,
    FACE_X_MIN, FACE_Y_MAX, FACE_Y_MIN, FACE_Z_MAX, FACE_Z_MIN, RfBoundaryBc, RfRegionSpec, RfTetMesh,
    analytic_cyl_cavity_tm010, analytic_rect_cavity_te101, analytic_sphere_cavity_tm011, solve_cavity_eigenmodes,
    solve_driven_3d,
};
use super::materials::{C0, RfMaterial, RfPreset};
use super::multiphysics::{
    CavityDetuningConfig, CavityGeometry, CavityTunerConfig, CircuitLoadSpec, FdtdCircuitCoSimConfig, MatchingStage,
    MatchingTopology, MicrowaveHeatingConfig, PidControlConfig, RectifierCircuitSpec, RlcBranch, RlcCircuitPortSpec,
    SlabBacking, design_l_section_match, solve_microwave_heating_1d, solve_microwave_heating_2d,
    solve_rf_circuit_harmonic_zin, solve_rf_circuit_transient_fdtd, solve_rf_circuit_transient_tline,
    solve_rf_thermal_structural_detuning,
};
use super::network::{
    AfsConfig, NPortMatrix, VectorFitConfig, adaptive_frequency_sweep, export_spice_subckt,
    solve_branch_line_coupler, solve_quarter_wave_transformer, solve_wilkinson_divider, vector_fit_1port,
};
use super::tline::{
    BergeronLine, TlineCrossSection, TlineFdConfig, TlineFdtdConfig, TlineSection, TlineSectionModel,
    TlineTransientLoad, TlineWaveform, extract_tline_params, extract_tline_params_sweep, run_bergeron_transient,
    run_tline_fdtd_transient, solve_tline_fd,
};
use crate::comp_def::{Cat, CompDef, Dim, Domain, Physics, Side, interface};
use crate::exec::STOPPED;
use crate::issue::Issue;
use crate::model::{Component, Project, Value};
use crate::params::P;
use crate::pde::field2d::{PdeFieldViz, PdeFrame};
use crate::pde::mesh::SimplexMesh;
use crate::result::{ChannelMeta, Curve, CurveDomain};
use crate::run::CaseResult;
use crate::validate::analysis_map;
use crate::wbm_link::Spectrum;

// =================================================================================================
// Kind constants & choice tables
// =================================================================================================

pub const RF_CAVITY_3D: &str = "rf_cavity_3d";
pub const RF_FDTD_3D: &str = "rf_fdtd_3d";
pub const RF_EM_2D: &str = "rf_em_2d";
pub const RF_ANTENNA: &str = "rf_antenna";
pub const RF_TLINE: &str = "rf_tline";
pub const RF_MICROWAVE_HEATING: &str = "rf_microwave_heating";

/// All model-map RF and microwave electromagnetics component kinds.
pub const KINDS: &[&str] = &[
    RF_CAVITY_3D,
    RF_FDTD_3D,
    RF_EM_2D,
    RF_ANTENNA,
    RF_TLINE,
    RF_MICROWAVE_HEATING,
];

pub const CAVITY_STUDY_MODES: &[&str] = &[
    "Eigenmodes & Q (Lossy IBC)",
    "Driven Waveguide S-Params (AFS)",
    "Thermal-Structural Detuning",
];
pub const CAVITY_GEOMS: &[&str] = &["Rectangular", "Cylindrical", "Spherical"];
pub const CAVITY_WALL_MATS: &[&str] = &["Copper", "Aluminum", "Silver", "PEC (Lossless)"];

pub const FDTD_MODES: &[&str] = &[
    "Waveguide Wideband S-Params",
    "Microstrip Patch Antenna",
    "Cavity FFT Resonance",
    "1D Dispersive Slab (ADE)",
    "Circuit-Coupled Port Co-Sim",
];
pub const FDTD_DISPERSIONS: &[&str] = &["Constant Dielectric", "Debye", "Drude", "Lorentz"];

pub const EM2D_SOLVERS: &[&str] = &[
    "Floquet Periodic FEM",
    "Scattered-Field RCS (FEM)",
    "Boundary Mode Analysis (2.5D)",
    "Time-Explicit DG-TD (LSERK4)",
];
pub const EM2D_POLS: &[&str] = &["TE (Ez)", "TM (Hz)"];
pub const EM2D_STRUCTS: &[&str] = &[
    "Dielectric Slab",
    "Salisbury / Resistive Sheet (TBC)",
    "PEC Cylinder",
    "Coaxial Cross-Section",
    "Rectangular Cross-Section",
];

pub const ANT_METHODS: &[&str] = &[
    "3D Wire MoM (Dipole / Array)",
    "3D Physical Optics RCS",
    "2D Open-Region BEM (CFIE)",
    "Exact Mie Sphere Reference",
];
pub const ANT_TARGETS: &[&str] = &[
    "Half-Wave Dipole",
    "Quarter-Wave Monopole",
    "Linear Phased Array",
    "PEC Flat Plate",
    "PEC Sphere",
    "PEC Cylinder",
];

pub const TLINE_MODES: &[&str] = &[
    "Cross-Section Parameters (TLP)",
    "1D Frequency-Domain Line (TL)",
    "1D Transient Bergeron (TLT)",
    "1D Transient FDTD (TLT)",
    "Wilkinson 3-Port Divider",
    "Branch-Line 90-deg Coupler",
    "Quarter-Wave Transformer",
    "Transient Rectifier Co-Sim",
];
pub const TLINE_XSECS: &[&str] = &[
    "Coaxial (Analytic)",
    "Coaxial (2D FEM)",
    "Microstrip",
    "Stripline",
    "Coplanar Waveguide",
    "Twin-Lead",
];
pub const TLINE_LOADS: &[&str] = &["Resistor", "Open", "Short", "Capacitor", "Inductor", "Schottky Diode"];

pub const MWH_DIMS: &[&str] = &["1D Stratified Slab", "2D Waveguide Cavity (TE10)"];
pub const MWH_MATS: &[&str] = &[
    "Distilled Water (Kaatze T-dep)",
    "Biological Muscle (Debye)",
    "Lossy Ceramic (Constant)",
    "Custom",
];
pub const MWH_BACKINGS: &[&str] = &["Matched / Open", "Air", "PEC Reflector"];

// =================================================================================================
// DomainDescriptor predicates & documentation hooks
// =================================================================================================

/// Returns `true` if `kind` is one of the six RF/microwave model-map component kinds.
pub fn is_rf(kind: &str) -> bool {
    KINDS.contains(&kind)
}

/// Returns `true` if `p` contains at least one RF/microwave component.
pub fn has_rf(p: &Project) -> bool {
    p.components.iter().any(|c| is_rf(&c.kind))
}

/// Whether the model is driven exclusively by RF/microwave analysis components (standalone or
/// wired to passive parts, circuit sources/loads, thermal BCs, or PID controllers on the map).
pub fn rf_only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, is_rf)
}

/// Physics filter classification for library panels (`DomainDescriptor::physics`).
pub fn physics(def: &CompDef) -> Option<Vec<Physics>> {
    match def.kind {
        RF_CAVITY_3D | RF_MICROWAVE_HEATING => Some(vec![Physics::Electric, Physics::Magnetic, Physics::Thermal]),
        RF_FDTD_3D | RF_EM_2D | RF_ANTENNA | RF_TLINE => Some(vec![Physics::Electric, Physics::Magnetic]),
        _ => None,
    }
}

/// Import-only component description overrides (`DomainDescriptor::import_only_desc`).
pub fn import_only_desc(kind: &str) -> Option<&'static str> {
    Some(match kind {
        RF_CAVITY_3D => {
            "3D H(curl) Nédélec (Whitney 1-form) finite-element RF cavity and waveguide solver. Computes spurious-free cavity eigenmodes and lossy IBC quality factors (Q_c, Q_d), Loewner-AAA adaptive frequency sweeps (AFS) for rectangular waveguide S-parameters, and two-way thermal-structural Slater frequency detuning with optional PI tuner compensation. Runs standalone; optionally wire 'part', 'heat', or 'signal' to import cavity geometry/material, lumped thermal parameters, or PI tuner gains once before running."
        }
        RF_FDTD_3D => {
            "Explicit 3D Yee-grid FDTD electromagnetic wave solver with CFS-CPML absorbing boundaries, ADE dispersive media (Debye, Drude, Lorentz), 3D near-to-far-field (NTFF) radiation patterns, and live RLC circuit-port co-simulation. Supports wideband TE10 waveguide S-parameters, probe-fed microstrip patch antennas, cavity FFT resonance, 1D dispersive slabs, and circuit-coupled ports. Runs standalone; optionally wire 'part' or 'port' to import geometry, dielectric properties, or source impedance/amplitude once before running."
        }
        RF_EM_2D => {
            "2D high-frequency electromagnetic wave solver suite combining Bloch-Floquet periodic FEM (with thin-sheet resistive/TBC Salisbury screens), 2D scattered-field RCS with Stratton-Chu far field, 2.5D mixed Nédélec + P1 cross-section boundary mode analysis, and time-explicit LSERK4 discontinuous Galerkin (DG-TD) propagation. Runs standalone; optionally wire 'part' to import domain dimensions and permittivity once before running."
        }
        RF_ANTENNA => {
            "Full-wave and asymptotic antenna radiation and radar cross-section (RCS) solver: 3D thin-wire Method of Moments (dipoles, monopoles, linear phased arrays), 3D Physical Optics (PO) faceted RCS, 2D open-region CFIE BEM, exact Mie sphere series, and automatic L-section or wired-RLC harmonic impedance matching. Runs standalone; optionally wire 'part' or 'port' to import target geometry or lumped R/L/C matching components once before running."
        }
        RF_TLINE => {
            "RF transmission-line cross-section parameter extractor (TLP: coaxial analytic/2D FEM, microstrip, stripline, CPW, twin-lead), 1D frequency-domain ABCD solver (TL), 1D time-domain Bergeron and Telegrapher FDTD transient solvers (TLT), passive multi-port networks (Wilkinson divider, 90-deg branch-line coupler, quarter-wave transformer), nonlinear Schottky rectifier co-simulation, and passive Vector-Fit SPICE .subckt export. Runs standalone; optionally wire 'port1' or 'port2' to import source/load R/L/C/diode values once before running."
        }
        RF_MICROWAVE_HEATING => {
            "Two-way coupled electromagnetic-thermal microwave heating solver for 1D stratified dielectric slabs and 2D TE10 rectangular waveguide cavities. Captures temperature-dependent dielectric permittivity and loss (Kaatze water, Debye muscle tissue, constant ceramic, or custom), convection and Stefan-Boltzmann radiation cooling, closed-loop PID temperature control, and strict discrete energy conservation. Runs standalone; optionally wire 'part', 'heat', or 'signal' to import slab geometry/material, convection/radiation parameters, or PID gains once before running."
        }
        _ => return None,
    })
}

/// Per-attribute help overrides for RF kinds (all detailed help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `omp::docs` (`DomainDescriptor::channel_notes`).
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    let s = match kind {
        RF_CAVITY_3D => {
            "3D H(curl) Nédélec (Whitney 1-form) finite-element RF cavity and waveguide component.\n\n\
- Modes: (1) Eigenmodes & Q (Lossy IBC) with discrete gradient deflation against exact rectangular TE101, cylindrical TM010, and spherical TM011 benchmarks; (2) Driven Waveguide S-Params (AFS) using Loewner-AAA rational interpolation; (3) Thermal-Structural Detuning combining 3D Slater perturbation df/dT, temperature-dependent sigma(T) wall Q(T), Lorentzian wall heating, and optional PI frequency tuner.\n\
- Model-map imports: 'part' supplies cavity dimensions and material (eps_r, sigma_el, CTE); 'heat' (th_mass, th_convection, th_temperature) supplies C_th, G_th, T_amb; 'signal' (ctl_pid) enables the PI tuner and imports Kp/Ki.\n\
- Outputs: resonant frequency [Hz], quality factor Q [-], analytic references, |S11| / |S21| [dB], AFS eval count & speedup, df/dT [Hz/K], temperature [K], and frequency shift [Hz]."
        }
        RF_FDTD_3D => {
            "3D explicit Yee-grid FDTD wideband electromagnetic wave solver.\n\n\
- Modes: (1) Waveguide Wideband S-Params (TE10 single-pulse DFT sweep with optional dielectric slab); (2) Microstrip Patch Antenna (probe-fed finite-ground patch with full CFS-CPML and 3D NTFF E/H-plane directivity); (3) Cavity FFT Resonance (broadband impulse + Hann-windowed FFT); (4) 1D Dispersive Slab (ADE Debye/Drude/Lorentz checked against exact Fresnel reflection/transmission); (5) Circuit-Coupled Port Co-Sim (live Norton RLC port exchange).\n\
- Model-map imports: 'part' supplies guide/slab dimensions and permittivity; 'port' (el_resistor, el_vsource) supplies Z0/R_source and excitation amplitude.\n\
- Outputs: |S11| / |S21| [dB], E-plane and H-plane directivity [dBi], port voltage [V], resonant frequency [Hz], radiation efficiency [-], and delivered energy [J]."
        }
        RF_EM_2D => {
            "2D high-frequency electromagnetic wave solver suite.\n\n\
- Solvers: (1) Floquet Periodic FEM with oblique plane-wave incidence, UPML, diffraction orders, and thin-sheet resistive/TBC Salisbury absorbers; (2) Scattered-Field RCS (FEM) with 4-sided UPML and Stratton-Chu bistatic echo width; (3) Boundary Mode Analysis (2.5D) using spurious-free mixed Nédélec + P1 elements for coaxial and rectangular cross-sections; (4) Time-Explicit DG-TD (LSERK4) on unstructured triangles.\n\
- Model-map imports: 'part' supplies domain length/period and dielectric permittivity eps_r.\n\
- Outputs: |R0|, |T0|, absorption, power balance error, monostatic/bistatic echo width [m], dominant n_eff and cutoff frequency [Hz], DG peak frequency [Hz], DG energy drift [-], and 2D field visualization."
        }
        RF_ANTENNA => {
            "Antenna radiation, impedance matching, and asymptotic/exact RCS solver.\n\n\
- Methods: (1) 3D Wire MoM (half-wave dipole, quarter-wave monopole over PEC ground, uniform linear phased array with progressive beam steering); (2) 3D Physical Optics RCS (Gordon facet integration for flat plates, spheres, cylinders); (3) 2D Open-Region BEM (CFIE for PEC cylinders and strips); (4) Exact Mie Sphere Reference series.\n\
- Model-map imports: 'part' supplies target dimensions; 'port' (el_resistor, el_capacitor, el_inductor) couples a harmonic matching network via solve_rf_circuit_harmonic_zin, or enable auto_match for exact L-section synthesis.\n\
- Outputs: Re(Z_in) & Im(Z_in) [Ohm], |S11| & matched |S11| [dB], peak directivity & realized gain [dBi], HPBW [deg], axial ratio [dB], monostatic RCS [m^2, dBsm], and directivity / bistatic RCS curves."
        }
        RF_TLINE => {
            "RF transmission-line parameter extraction, 1D frequency/time-domain propagation, multi-port networks, and nonlinear rectifier co-simulation.\n\n\
- Modes: Cross-Section Parameters (TLP: analytic/2D-FEM coaxial, microstrip, stripline, CPW, twin-lead), 1D Frequency-Domain Line (TL), 1D Transient Bergeron & Telegrapher FDTD (TLT), Wilkinson 3-port divider, 90-deg branch-line coupler, quarter-wave transformer, and Transient Rectifier Co-Sim (Bergeron line + Schottky diode + RC filter).\n\
- Model-map imports: 'port1' (el_vsource, el_resistor) supplies source amplitude and R_s; 'port2' (el_resistor, el_capacitor, el_inductor, el_diode) supplies far-end load parameters.\n\
- Outputs: Z0 [Ohm], eps_eff [-], attenuation [dB/m], RLGC per unit length, |S11| / |S21| / |S23| [dB], V_in / V_load [V], DC output voltage [V], RF-to-DC efficiency [-], line power loss [W], and optional passive Vector-Fit SPICE .subckt logged to run output."
        }
        RF_MICROWAVE_HEATING => {
            "Two-way coupled electromagnetic-thermal microwave heating study.\n\n\
- Formulations: 1D stratified dielectric slab (exact multi-layer transfer matrix + implicit finite-volume heat conduction) and 2D TE10 rectangular waveguide cavity (Q4 Helmholtz FEM + 2D implicit thermal FVM with reused sparse LU factorizations).\n\
- Materials: Kaatze (1989) T-dependent distilled water, Debye biological muscle tissue, constant lossy ceramic, or custom (eps_r, tan_delta, rho, cp, k_th).\n\
- Model-map imports: 'part' supplies slab thickness, area, and material properties; 'heat' (th_convection, th_temperature, th_radiation) supplies h_conv, T_amb, and emissivity; 'signal' (ctl_pid) enables closed-loop PID temperature control and imports Kp/Ki/setpoint.\n\
- Outputs: T_max & T_mean [K], P_in & P_abs [W], |S11| [dB], discrete energy balance residual [-], final 1D temperature profile, and 2D temperature / RF power density fields."
        }
        _ => return None,
    };
    Some(s)
}

// =================================================================================================
// Typed parameter schemas (`define_params!`)
// =================================================================================================

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rf_cavity_3d`.
    pub struct RfCavity3dParams {
        study_mode: choice("Study mode", "Study", CAVITY_STUDY_MODES, CAVITY_STUDY_MODES[0])
            .help("Select 3D H(curl) cavity eigenmodes & Q, driven rectangular waveguide S-parameter sweep with Loewner-AAA AFS, or two-way thermal-structural Slater detuning."),
        geometry: choice("Cavity geometry", "Geometry", CAVITY_GEOMS, CAVITY_GEOMS[0])
            .help("3D metallic cavity shape: Rectangular box (a × b × d), Circular cylinder (radius R, height h), or Sphere (radius R)."),
        wall_material: choice("Wall conductor", "Material", CAVITY_WALL_MATS, CAVITY_WALL_MATS[0])
            .help("Conductor preset supplying surface impedance R_s, conductivity temperature law sigma(T), and thermal expansion CTE (or lossless PEC)."),
        dim_a: num("Broad-wall width a", "Geometry", "m", 0.02286)
            .help("Rectangular cavity or waveguide broad-wall dimension a along x [m] (default 0.02286 m = WR-90 X-band)."),
        dim_b: num("Height b", "Geometry", "m", 0.01016)
            .help("Rectangular cavity or waveguide height b along y [m] (default 0.01016 m = WR-90 X-band)."),
        dim_d: num("Length / depth d", "Geometry", "m", 0.02286)
            .help("Rectangular cavity depth or waveguide propagation length d along z [m]."),
        radius: num("Cavity radius R", "Geometry", "m", 0.012192)
            .when("geometry", &CAVITY_GEOMS[1..])
            .help("Radius R [m] of the cylindrical or spherical cavity."),
        height: num("Cylinder height h", "Geometry", "m", 0.01016)
            .when("geometry", &CAVITY_GEOMS[1..2])
            .help("Axial height h [m] of the circular cylindrical cavity."),
        eps_r: num("Fill permittivity ε_r", "Material", "-", 1.0)
            .help("Relative permittivity eps_r of the homogeneous dielectric cavity fill (1.0 = air/vacuum) [-]."),
        tan_delta: num("Fill loss tangent tan δ", "Material", "-", 0.0)
            .help("Dielectric loss tangent tan(delta) of the cavity fill contributing volume loss 1/Q_d [-]."),
        sigma_wall: num("Wall conductivity σ", "Material", "S/m", 5.7e7)
            .help("Electrical conductivity sigma [S/m] of lossy metallic cavity walls (ignored when wall_material is PEC)."),
        n_modes: int("Eigenmodes to compute", "Solver", 1)
            .when("study_mode", &CAVITY_STUDY_MODES[..1])
            .help("Number of lowest nonzero physical cavity eigenmodes to solve (clamped to 1..6)."),
        mesh_n: int("Mesh subdivisions", "Solver", 4)
            .help("Base tetrahedral mesh subdivision count along the dominant dimension (clamped for fast release solves)."),
        f_start: num("Sweep start frequency", "Driven Sweep", "Hz", 8.0e9)
            .when("study_mode", &CAVITY_STUDY_MODES[1..2])
            .help("Lower frequency bound [Hz] of the driven waveguide AFS sweep (choose above TE10 cutoff c0 / (2a))."),
        f_stop: num("Sweep stop frequency", "Driven Sweep", "Hz", 12.0e9)
            .when("study_mode", &CAVITY_STUDY_MODES[1..2])
            .help("Upper frequency bound [Hz] of the driven waveguide AFS sweep (must exceed f_start)."),
        n_freq: int("Frequency points", "Driven Sweep", 15)
            .when("study_mode", &CAVITY_STUDY_MODES[1..2])
            .help("Number of dense output frequency points reconstructed by the Loewner-AAA rational surrogate."),
        p_in_w: num("CW input RF power P_in", "Thermal Detuning", "W", 100.0)
            .when("study_mode", &CAVITY_STUDY_MODES[2..])
            .help("Continuous-wave incident RF drive power P_in [W] feeding the cavity coupler."),
        beta_c: num("Coupler coupling β_c", "Thermal Detuning", "-", 1.0)
            .when("study_mode", &CAVITY_STUDY_MODES[2..])
            .help("Cavity input coupling coefficient beta_c = Q_0 / Q_e (1.0 = critical coupling) [-]."),
        c_th: num("Thermal capacitance C_th", "Thermal Detuning", "J/K", 50.0)
            .when("study_mode", &CAVITY_STUDY_MODES[2..])
            .help("Lumped thermal heat capacity C_th [J/K] of the cavity body (overridden by wired th_mass)."),
        g_th: num("Thermal conductance G_th", "Thermal Detuning", "W/K", 2.0)
            .when("study_mode", &CAVITY_STUDY_MODES[2..])
            .help("Lumped thermal conductance G_th [W/K] from cavity walls to ambient (overridden by wired th_convection)."),
        t_amb: num("Ambient temperature T_amb", "Thermal Detuning", "K", 293.15)
            .help("Reference and ambient temperature T_amb [K] (overridden by wired th_temperature / th_convection)."),
        t_end: num("Transient duration", "Thermal Detuning", "s", 60.0)
            .when("study_mode", &CAVITY_STUDY_MODES[2..])
            .help("Total transient thermal-detuning simulation duration [s]."),
        tuner_on: boolean("Enable PI frequency tuner", "Thermal Detuning", false)
            .when("study_mode", &CAVITY_STUDY_MODES[2..])
            .help("Activate closed-loop mechanical/piezo PI frequency tuner tracking the cold drive frequency (automatically enabled if ctl_pid is wired on 'signal')."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rf_fdtd_3d`.
    pub struct RfFdtd3dParams {
        mode: choice("Simulation mode", "Mode", FDTD_MODES, FDTD_MODES[0])
            .help("Select 3D explicit Yee FDTD study: wideband waveguide S-params, microstrip patch antenna with NTFF, cavity FFT resonance, 1D ADE dispersive slab, or circuit-coupled port co-sim."),
        dispersion: choice("Dispersion model (ADE)", "Material", FDTD_DISPERSIONS, FDTD_DISPERSIONS[0])
            .when("mode", &FDTD_MODES[3..4])
            .help("Auxiliary Differential Equation (ADE) constitutive dispersion model for the 1D slab: Constant, Debye, Drude, or Lorentz."),
        width_a: num("Waveguide / cavity width a", "Geometry", "m", 0.02286)
            .help("Waveguide broad-wall width or cavity x-dimension a [m] (default WR-90 = 0.02286 m)."),
        height_b: num("Waveguide / cavity height b", "Geometry", "m", 0.01016)
            .help("Waveguide narrow-wall height or cavity y-dimension b [m] (default WR-90 = 0.01016 m)."),
        length_l: num("Waveguide / cavity length L", "Geometry", "m", 0.045)
            .help("Waveguide propagation length or cavity z-dimension L [m]."),
        slab_eps_r: num("Slab permittivity ε_r", "Material", "-", 4.0)
            .help("Relative permittivity eps_r of the dielectric slab (1.0 = air/empty waveguide) [-]."),
        slab_sigma: num("Slab conductivity σ", "Material", "S/m", 0.0)
            .help("Electric conductivity sigma [S/m] of the dielectric slab."),
        slab_length: num("Slab thickness d", "Material", "m", 0.009)
            .help("Thickness d [m] of the centered waveguide slab or 1D dispersive slab (0 = empty guide)."),
        patch_w: num("Patch width W", "Patch Antenna", "m", 0.0372)
            .when("mode", &FDTD_MODES[1..2])
            .help("Radiating patch width W [m] perpendicular to the resonant current (default ~2.45 GHz FR-4 patch)."),
        patch_l: num("Patch length L", "Patch Antenna", "m", 0.0265)
            .when("mode", &FDTD_MODES[1..2])
            .help("Resonant patch length L [m] along the E-plane (sets fundamental TM010 frequency)."),
        sub_h: num("Substrate height h", "Patch Antenna", "m", 0.0016)
            .when("mode", &FDTD_MODES[1..2])
            .help("Dielectric substrate thickness h [m] between the ground plane and microstrip patch."),
        sub_eps_r: num("Substrate permittivity ε_r", "Patch Antenna", "-", 4.4)
            .when("mode", &FDTD_MODES[1..2])
            .help("Relative permittivity eps_r of the patch antenna dielectric substrate [-]."),
        sub_tan_d: num("Substrate loss tangent tan δ", "Patch Antenna", "-", 0.02)
            .when("mode", &FDTD_MODES[1..2])
            .help("Dielectric loss tangent tan(delta) of the patch substrate [-]."),
        feed_offset_y: num("Probe feed offset y_0", "Patch Antenna", "m", 0.0090)
            .when("mode", &FDTD_MODES[1..2])
            .help("Coaxial probe feed offset from patch center along the resonant length y [m] for 50-Ohm impedance matching."),
        z0_ohm: num("Port reference impedance Z_0", "Port & Sweep", "Ω", 50.0)
            .help("Port reference / source resistance Z_0 [Ohm] (overridden by wired el_resistor on 'port')."),
        f_start: num("Start frequency", "Port & Sweep", "Hz", 8.2e9)
            .help("Lower frequency [Hz] of the wideband DFT extraction sweep."),
        f_stop: num("Stop frequency", "Port & Sweep", "Hz", 12.4e9)
            .help("Upper frequency [Hz] of the wideband DFT extraction sweep (must exceed f_start)."),
        n_freq: int("Frequency points", "Port & Sweep", 21)
            .help("Number of frequency samples extracted from the single broadband FDTD pulse."),
        cells_per_lambda: num("Grid density (cells/λ)", "Discretization", "-", 14.0)
            .help("Spatial Yee cell density per shortest dielectric wavelength (minimum 8, typical 12–20) [-]."),
        n_steps: int("Time steps", "Discretization", 600)
            .help("Time-step count for Cavity FFT, 1D ADE slab, and Circuit-Coupled Port Co-Sim modes."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rf_em_2d`.
    pub struct RfEm2dParams {
        solver: choice("Solver method", "Solver", EM2D_SOLVERS, EM2D_SOLVERS[0])
            .help("Select 2D EM solver: Bloch-Floquet periodic FEM, scattered-field RCS FEM, 2.5D cross-section boundary modes, or time-explicit LSERK4 DG-TD."),
        polarization: choice("Polarization", "Wave", EM2D_POLS, EM2D_POLS[0])
            .help("2D scalar wave polarization: TE (Ez out-of-plane) or TM (Hz out-of-plane)."),
        structure: choice("Structure / cross-section", "Geometry", EM2D_STRUCTS, EM2D_STRUCTS[0])
            .help("2D scatterer, periodic unit cell, or waveguide cross-section geometry."),
        freq_hz: num("Operating frequency", "Wave", "Hz", 10.0e9)
            .help("Time-harmonic operating frequency f [Hz]."),
        theta_inc_deg: num("Incidence angle θ_inc", "Wave", "deg", 0.0)
            .help("Oblique plane-wave incidence angle measured from +x normal [deg] (|theta| < 85 deg)."),
        period_y: num("Unit-cell period / width y", "Geometry", "m", 0.015)
            .help("Periodic lattice pitch P_y, rectangular guide width, or DG-TD y-dimension [m]."),
        length_x: num("Domain length x", "Geometry", "m", 0.040)
            .help("Physical domain length L_x along x [m]."),
        slab_thick: num("Slab / spacer thickness", "Geometry", "m", 0.0075)
            .help("Dielectric slab thickness or Salisbury quarter-wave spacer thickness [m] (default 7.5 mm = lambda/4 at 10 GHz)."),
        eps_r: num("Relative permittivity ε_r", "Material", "-", 4.0)
            .help("Relative permittivity eps_r of the dielectric slab or waveguide fill [-]."),
        tan_delta: num("Dielectric loss tangent tan δ", "Material", "-", 0.0)
            .help("Dielectric loss tangent tan(delta) [-]."),
        sheet_rs_ohm: num("Resistive sheet R_s", "Material", "Ω/sq", 376.73)
            .help("Surface sheet resistance R_s [Ohm/sq] for the thin-sheet TBC / Salisbury screen (376.73 Ohm matches free space eta_0)."),
        radius_inner: num("Inner / cylinder radius r_in", "Geometry", "m", 0.002)
            .help("Inner coaxial conductor radius or periodic cylinder inclusion radius [m]."),
        radius_outer: num("Outer coax / scatterer radius r_out", "Geometry", "m", 0.006)
            .help("Outer coaxial conductor radius or scattered-field PEC cylinder radius [m] (must exceed r_in for coax)."),
        nx: int("Mesh cells along x", "Discretization", 32)
            .help("Discretization density along x (or azimuthal sectors for coaxial annulus)."),
        ny: int("Mesh cells along y", "Discretization", 10)
            .help("Discretization density along y (or radial rings for coaxial annulus)."),
        dg_order: int("DG polynomial order (1 or 2)", "Discretization", 2)
            .when("solver", &EM2D_SOLVERS[3..])
            .help("Nodal polynomial order p in {1, 2} for the LSERK4 discontinuous Galerkin time-domain solver."),
        n_modes: int("Modes to compute (2.5D)", "Discretization", 4)
            .when("solver", &EM2D_SOLVERS[2..3])
            .help("Number of guided cross-section eigenmodes requested from the 2.5D boundary mode solver (clamped to 1..8)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rf_antenna`.
    pub struct RfAntennaParams {
        method: choice("Solver method", "Method", ANT_METHODS, ANT_METHODS[0])
            .help("Select 3D thin-wire Method of Moments, 3D Physical Optics RCS, 2D open-region CFIE BEM, or exact analytical Mie sphere reference."),
        target: choice("Antenna / scatterer target", "Target", ANT_TARGETS, ANT_TARGETS[0])
            .help("Radiating wire antenna topology or metallic scattering target geometry."),
        freq_hz: num("Operating frequency", "Wave", "Hz", 1.0e9)
            .help("Time-harmonic operating frequency f [Hz] (default 1.0 GHz, lambda = 0.30 m)."),
        length_m: num("Wire length / height", "Geometry", "m", 0.1425)
            .help("Total dipole length, monopole height, or cylinder height [m] (default 0.1425 m ~ resonant half-wave dipole at 1 GHz)."),
        wire_radius_m: num("Wire radius a", "Geometry", "m", 0.0005)
            .help("Thin-wire conductor radius a [m] (must satisfy a << lambda and a < segment length)."),
        n_elements: int("Array elements N", "Array", 1)
            .help("Number of uniform linear array elements along x (1 = single dipole; >= 2 activates phased array)."),
        spacing_lambda: num("Array spacing d / λ", "Array", "-", 0.5)
            .help("Inter-element spacing in free-space wavelengths d / lambda [-]."),
        steer_deg: num("Main-beam steering angle", "Array", "deg", 0.0)
            .help("Progressive-phase main-beam scan angle measured from broadside [deg]."),
        plate_w: num("Flat plate width W", "RCS Target", "m", 0.30)
            .help("PEC flat-plate width W [m] (or 2D strip width in BEM mode)."),
        plate_h: num("Flat plate height H", "RCS Target", "m", 0.30)
            .help("PEC flat-plate height H [m] for 3D Physical Optics RCS."),
        radius_m: num("Sphere / cylinder radius R", "RCS Target", "m", 0.05)
            .help("Radius R [m] of the PEC sphere or cylinder scatterer."),
        z0_ohm: num("Port impedance Z_0", "Feed & Match", "Ω", 50.0)
            .help("Reference transmission-line / generator impedance Z_0 [Ohm] (overridden by wired el_resistor on 'port')."),
        n_segments: int("Wire segments / mesh density", "Discretization", 25)
            .help("Number of wire MoM segments or 2D BEM contour panels."),
        auto_match: boolean("Synthesize L-section match", "Feed & Match", false)
            .help("Automatically synthesize a lossless L-section matching network from Z_0 to Z_in at freq_hz and evaluate matched |S11|."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rf_tline`.
    pub struct RfTlineParams {
        mode: choice("Analysis mode", "Mode", TLINE_MODES, TLINE_MODES[0])
            .help("Select 2D cross-section RLGC extraction (TLP), 1D FD line (TL), 1D Bergeron/FDTD transient (TLT), multi-port passive network, or nonlinear Schottky rectifier co-sim."),
        cross_section: choice("Cross-section geometry", "Cross-Section", TLINE_XSECS, TLINE_XSECS[0])
            .help("Transmission-line cross-section model for RLGC, Z_0, eps_eff, and attenuation extraction."),
        load_kind: choice("Far-end load termination", "Termination", TLINE_LOADS, TLINE_LOADS[0])
            .help("Linear or nonlinear load connected at port 2 (far end z = l)."),
        freq_hz: num("Design / operating frequency", "Frequency", "Hz", 2.4e9)
            .help("Design frequency [Hz] for cross-section extraction, Wilkinson/coupler/transformer quarter-wave sections, and CW rectifier drive."),
        f_start: num("Sweep start frequency", "Frequency", "Hz", 1.0e9)
            .help("Start frequency [Hz] for frequency-domain S-parameter and TLP sweeps."),
        f_stop: num("Sweep stop frequency", "Frequency", "Hz", 4.0e9)
            .help("Stop frequency [Hz] for frequency-domain sweeps (must exceed f_start)."),
        n_freq: int("Frequency points", "Frequency", 31)
            .help("Number of uniformly spaced frequency samples across [f_start, f_stop]."),
        z0_ohm: num("Reference impedance Z_0", "Line", "Ω", 50.0)
            .help("System reference impedance Z_0 [Ohm] for S-parameters and multi-port network synthesis."),
        length_m: num("Line length ℓ", "Line", "m", 0.05)
            .help("Physical length l [m] of the transmission line section."),
        eps_r: num("Substrate / dielectric ε_r", "Cross-Section", "-", 2.2)
            .help("Relative permittivity eps_r of the cable insulation or PCB substrate [-]."),
        tan_delta: num("Dielectric loss tangent tan δ", "Cross-Section", "-", 0.001)
            .help("Dielectric loss tangent tan(delta) contributing shunt conductance G = omega * C * tan(delta) [-]."),
        sigma_cond: num("Conductor conductivity σ", "Cross-Section", "S/m", 5.8e7)
            .help("Conductor bulk electrical conductivity sigma [S/m] for skin-effect series resistance R(f)."),
        r_inner: num("Coax / wire radius r_in", "Cross-Section", "m", 0.00065)
            .help("Inner conductor radius [m] for coaxial cable or wire radius for twin-lead."),
        r_outer: num("Coax outer radius / spacing r_out", "Cross-Section", "m", 0.00220)
            .help("Outer shield inner radius [m] for coaxial cable (must exceed r_inner) or center-to-center spacing for twin-lead."),
        trace_w: num("Trace width w", "Cross-Section", "m", 0.003)
            .help("Signal trace width w [m] for microstrip, stripline, and coplanar waveguide."),
        sub_h: num("Substrate height h", "Cross-Section", "m", 0.0016)
            .help("Substrate height h [m] for microstrip/CPW (stripline ground spacing is 2h)."),
        r_source_ohm: num("Source resistance R_s", "Termination", "Ω", 50.0)
            .help("Thevenin source internal resistance R_s [Ohm] at port 1 (overridden by wired el_resistor on 'port1')."),
        r_load_ohm: num("Load resistance R_L", "Termination", "Ω", 100.0)
            .help("Far-end load resistance R_L [Ohm] at port 2 (overridden by wired el_resistor on 'port2')."),
        c_load_f: num("Load capacitance C_L", "Termination", "F", 10.0e-12)
            .help("Far-end capacitive load or rectifier filter capacitance C_L [F] (overridden by wired el_capacitor on 'port2')."),
        v_source_v: num("Source amplitude V_s", "Termination", "V", 2.0)
            .help("Open-circuit source voltage amplitude V_s [V] at port 1 (overridden by wired el_vsource on 'port1')."),
        t_end_s: num("Transient duration t_end", "Transient", "s", 4.0e-9)
            .help("Total transient simulation time window t_end [s] for Bergeron, FDTD, and rectifier modes."),
        export_spice: boolean("Log Vector-Fit SPICE .subckt", "Export", false)
            .help("Fits a strictly stable, passive rational admittance model via Vector Fitting and writes the equivalent SPICE .subckt netlist to the run log."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rf_microwave_heating`.
    pub struct RfMicrowaveHeatingParams {
        dimension: choice("Model dimension", "Study", MWH_DIMS, MWH_DIMS[0])
            .help("1D stratified dielectric slab (exact multi-layer EM transfer matrix) or 2D TE10 rectangular waveguide cavity (Q4 FEM + 2D implicit FVM)."),
        material_preset: choice("Dielectric load preset", "Material", MWH_MATS, MWH_MATS[0])
            .help("Dielectric and thermal property model: Kaatze T-dependent distilled water, Debye biological muscle tissue, constant lossy ceramic, or custom."),
        backing: choice("Back-face EM boundary", "EM Boundary", MWH_BACKINGS, MWH_BACKINGS[0])
            .help("Electromagnetic boundary condition behind the dielectric load: Matched (zero back reflection), Air, or PEC Reflector."),
        freq_hz: num("RF carrier frequency", "RF Source", "Hz", 2.45e9)
            .help("Microwave carrier frequency f [Hz] (default 2.45 GHz ISM band)."),
        p_in_w: num("Incident RF power P_in", "RF Source", "W", 500.0)
            .help("Constant CW incident RF power P_in [W] (used as actuator upper bound when PID control is active)."),
        slab_thick_m: num("Slab thickness / length L", "Geometry", "m", 0.04)
            .help("Dielectric slab thickness L [m] along wave propagation axis x (overridden by wired 'part')."),
        area_m2: num("Illuminated beam area A", "Geometry", "m²", 0.01)
            .help("Cross-sectional illuminated beam area A [m^2] in 1D slab mode (overridden by wired 'part')."),
        eps_r: num("Custom permittivity ε_r", "Material", "-", 4.0)
            .help("Relative permittivity eps_r when material_preset is Custom [-]."),
        tan_delta: num("Custom loss tangent tan δ", "Material", "-", 0.15)
            .help("Dielectric loss tangent tan(delta) when material_preset is Custom [-]."),
        rho: num("Density ρ", "Material", "kg/m³", 998.0)
            .help("Mass density rho [kg/m^3] when material_preset is Custom."),
        cp: num("Specific heat c_p", "Material", "J/(kg·K)", 4184.0)
            .help("Specific heat capacity c_p [J/(kg*K)] when material_preset is Custom."),
        k_th: num("Thermal conductivity k", "Material", "W/(m·K)", 0.60)
            .help("Thermal conductivity k_th [W/(m*K)] when material_preset is Custom."),
        t_init_k: num("Initial temperature T_0", "Thermal", "K", 293.15)
            .help("Initial uniform temperature T_0 [K] of the dielectric load."),
        t_amb_k: num("Ambient temperature T_amb", "Thermal", "K", 293.15)
            .help("Ambient convection and radiation sink temperature T_amb [K] (overridden by wired th_temperature / th_convection)."),
        h_conv: num("Convection coefficient h", "Thermal", "W/(m²·K)", 15.0)
            .help("Surface convective heat-transfer coefficient h [W/(m^2*K)] on exposed load faces (overridden by wired th_convection)."),
        emissivity: num("Surface emissivity ε", "Thermal", "-", 0.85)
            .help("Surface radiative emissivity eps in [0, 1] for Stefan-Boltzmann cooling (overridden by wired th_radiation)."),
        t_end_s: num("Heating duration t_end", "Transient", "s", 120.0)
            .help("Total coupled EM-thermal heating duration t_end [s]."),
        n_steps: int("Thermal time steps", "Transient", 40)
            .help("Number of coupled EM-thermal macro-steps across [0, t_end_s] (minimum 2)."),
        nx: int("Spatial cells along x", "Discretization", 30)
            .help("Number of finite-volume cells along propagation direction x (minimum 6)."),
        pid_enabled: boolean("Enable PID temperature control", "Control", false)
            .help("Regulate incident RF power P_in(t) via closed-loop PI control to track t_setpoint_k (automatically enabled if ctl_pid is wired on 'signal')."),
        t_setpoint_k: num("PID target peak T_sp", "Control", "K", 333.15)
            .when("pid_enabled", &["true"])
            .help("Closed-loop target peak dielectric temperature T_sp [K]."),
        pid_kp: num("PID proportional gain K_p", "Control", "W/K", 80.0)
            .when("pid_enabled", &["true"])
            .help("PID proportional power gain K_p [W/K] (overridden by wired ctl_pid)."),
        pid_ki: num("PID integral gain K_i", "Control", "W/(K·s)", 0.4)
            .when("pid_enabled", &["true"])
            .help("PID integral power gain K_i [W/(K*s)] (overridden by wired ctl_pid)."),
    }
}

// =================================================================================================
// Component library definitions (`defs()`)
// =================================================================================================

/// Library definitions for all six RF / microwave electromagnetics components.
pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: RF_CAVITY_3D,
            name: "RF 3D Cavity & Waveguide (H(curl) FEM)",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[],
            icon: "RF3",
            chrono: "RF 3D H(curl) FEM: cavity eigenmodes & Q, driven waveguide AFS, Slater thermal detuning",
            description: import_only_desc(RF_CAVITY_3D).unwrap_or(""),
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("port", Domain::Electric, false, Side::Bottom),
                interface("heat", Domain::Heat, false, Side::Right),
                interface("signal", Domain::Signal, false, Side::Top),
            ],
            params: RfCavity3dParams::param_defs(),
        },
        CompDef {
            kind: RF_FDTD_3D,
            name: "RF 3D Explicit FDTD (CPML / Wideband)",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[],
            icon: "FDTD",
            chrono: "RF 3D Yee FDTD: CFS-CPML, ADE dispersion, NTFF patch antenna & circuit port co-sim",
            description: import_only_desc(RF_FDTD_3D).unwrap_or(""),
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("port", Domain::Electric, false, Side::Bottom),
                interface("heat", Domain::Heat, false, Side::Right),
            ],
            params: RfFdtd3dParams::param_defs(),
        },
        CompDef {
            kind: RF_EM_2D,
            name: "RF 2D EM Waves (Floquet / Mode / DG-TD)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "EM2D",
            chrono: "RF 2D EM: Bloch-Floquet FEM, scattered-field RCS, 2.5D boundary modes & LSERK4 DG-TD",
            description: import_only_desc(RF_EM_2D).unwrap_or(""),
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("port", Domain::Electric, false, Side::Bottom),
                interface("heat", Domain::Heat, false, Side::Right),
            ],
            params: RfEm2dParams::param_defs(),
        },
        CompDef {
            kind: RF_ANTENNA,
            name: "RF Antenna, Far-Field & Asymptotic RCS (MoM / BEM / PO)",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[],
            icon: "ANT",
            chrono: "RF Antenna & RCS: 3D Wire MoM, Physical Optics, 2D CFIE BEM, Mie sphere & L-match",
            description: import_only_desc(RF_ANTENNA).unwrap_or(""),
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("port", Domain::Electric, false, Side::Bottom),
                interface("signal", Domain::Signal, false, Side::Top),
            ],
            params: RfAntennaParams::param_defs(),
        },
        CompDef {
            kind: RF_TLINE,
            name: "RF Transmission Line & Multi-Port Network (TL / TLT / TLP)",
            dim: Dim::D1,
            cat: Cat::Analysis,
            also: &[],
            icon: "TL",
            chrono: "RF Transmission Line: TLP RLGC, 1D FD/Bergeron/FDTD, Wilkinson/coupler & rectifier co-sim",
            description: import_only_desc(RF_TLINE).unwrap_or(""),
            interfaces: vec![
                interface("port1", Domain::Electric, false, Side::Left),
                interface("port2", Domain::Electric, false, Side::Right),
                interface("heat", Domain::Heat, false, Side::Bottom),
            ],
            params: RfTlineParams::param_defs(),
        },
        CompDef {
            kind: RF_MICROWAVE_HEATING,
            name: "RF Microwave Heating (Two-Way EM-Thermal)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "MWH",
            chrono: "RF Two-Way EM-Thermal: 1D slab & 2D TE10 waveguide microwave heating with PID control",
            description: import_only_desc(RF_MICROWAVE_HEATING).unwrap_or(""),
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("port", Domain::Electric, false, Side::Bottom),
                interface("heat", Domain::Heat, false, Side::Right),
                interface("signal", Domain::Signal, false, Side::Top),
            ],
            params: RfMicrowaveHeatingParams::param_defs(),
        },
    ]
}

// =================================================================================================
// Local parameter & validation helpers
// =================================================================================================

fn local_default(kind: &str, key: &str) -> Option<Value> {
    defs().into_iter().find(|d| d.kind == kind).and_then(|d| d.param(key).map(|p| p.default.clone()))
}

fn p_num(p: &P<'_>, key: &str) -> Result<f64, String> {
    if p.comp.params.contains_key(key) {
        return p.num(key);
    }
    match local_default(&p.comp.kind, key) {
        Some(Value::Num(v)) => Ok(v),
        Some(Value::Int(i)) => Ok(i as f64),
        _ => p.num(key),
    }
}

fn p_int(p: &P<'_>, key: &str) -> Result<i32, String> {
    Ok(p_num(p, key)?.round() as i32)
}

fn p_choice(p: &P<'_>, key: &str) -> String {
    if p.comp.params.contains_key(key) {
        return p.choice(key);
    }
    local_default(&p.comp.kind, key).map(|v| v.display()).unwrap_or_default()
}

fn warn_unaccepted_imports(project: &Project, comp_id: u32, iface: &str, accepted: &[&str], out: &mut Vec<Issue>) {
    for other in analysis_map::connected_on_iface(project, comp_id, iface) {
        if !accepted.contains(&other.kind.as_str()) {
            out.push(Issue {
                error: false,
                comp: Some(comp_id),
                conn: None,
                msg: format!(
                    "interface '{iface}' does not import '{}' ({}): accepted kinds are {}",
                    other.kind,
                    other.name,
                    accepted.join(", ")
                ),
            });
        }
    }
}

fn warn_component_imports(project: &Project, c: &Component, out: &mut Vec<Issue>) {
    match c.kind.as_str() {
        RF_CAVITY_3D => {
            warn_unaccepted_imports(project, c.id, "part", &["fe_solid", "fe_shell", "body"], out);
            warn_unaccepted_imports(
                project,
                c.id,
                "port",
                &["el_vsource", "el_resistor", "el_ground"],
                out,
            );
            warn_unaccepted_imports(
                project,
                c.id,
                "heat",
                &["th_mass", "th_convection", "th_temperature", "th_conduction", "temperature_bc", "convection_bc"],
                out,
            );
            warn_unaccepted_imports(project, c.id, "signal", &["ctl_pid"], out);
        }
        RF_FDTD_3D => {
            warn_unaccepted_imports(project, c.id, "part", &["fe_solid", "fe_shell", "body"], out);
            warn_unaccepted_imports(project, c.id, "port", &["el_resistor", "el_vsource", "el_ground"], out);
            warn_unaccepted_imports(
                project,
                c.id,
                "heat",
                &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
                out,
            );
        }
        RF_EM_2D => {
            warn_unaccepted_imports(project, c.id, "part", &["fe_solid", "fe_shell", "body"], out);
            warn_unaccepted_imports(project, c.id, "port", &["el_vsource", "el_resistor", "el_ground"], out);
            warn_unaccepted_imports(
                project,
                c.id,
                "heat",
                &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
                out,
            );
        }
        RF_ANTENNA => {
            warn_unaccepted_imports(project, c.id, "part", &["fe_solid", "fe_shell", "body"], out);
            warn_unaccepted_imports(
                project,
                c.id,
                "port",
                &["el_resistor", "el_capacitor", "el_inductor", "el_vsource", "el_ground"],
                out,
            );
            warn_unaccepted_imports(project, c.id, "signal", &["ctl_pid"], out);
        }
        RF_TLINE => {
            warn_unaccepted_imports(project, c.id, "port1", &["el_vsource", "el_resistor", "el_ground"], out);
            warn_unaccepted_imports(
                project,
                c.id,
                "port2",
                &["el_resistor", "el_capacitor", "el_inductor", "el_diode", "el_ground"],
                out,
            );
            warn_unaccepted_imports(
                project,
                c.id,
                "heat",
                &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
                out,
            );
        }
        RF_MICROWAVE_HEATING => {
            warn_unaccepted_imports(project, c.id, "part", &["fe_solid", "fe_shell", "body"], out);
            warn_unaccepted_imports(project, c.id, "port", &["el_vsource", "el_resistor", "el_ground"], out);
            warn_unaccepted_imports(
                project,
                c.id,
                "heat",
                &[
                    "th_convection",
                    "th_temperature",
                    "th_radiation",
                    "convection_bc",
                    "temperature_bc",
                    "radiation_bc",
                ],
                out,
            );
            warn_unaccepted_imports(project, c.id, "signal", &["ctl_pid"], out);
        }
        _ => {}
    }
}

/// Validates every RF / microwave component in `project`.
pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_rf(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: u32, msg: String| {
        out.push(Issue { error: true, comp: Some(id), conn: None, msg });
    };

    if !rf_only(project) {
        for c in &comps {
            out.push(Issue {
                error: false,
                comp: Some(c.id),
                conn: None,
                msg: "RF / microwave analysis component coexists with other physics and will run as a companion standalone analysis (outputs merged into the case result)".into(),
            });
            warn_component_imports(project, c, out);
        }
    }

    for c in comps {
        if rf_only(project) {
            warn_component_imports(project, c, out);
        }
        let p = P { comp: c, project, case: 0 };
        let check_pos = |out: &mut Vec<Issue>, key: &str| match p_num(&p, key) {
            Ok(v) if v.is_finite() && v > 0.0 => {}
            Ok(v) => err(out, c.id, format!("'{key}' must be positive (got {v})")),
            Err(e) => err(out, c.id, e),
        };
        let check_nonneg = |out: &mut Vec<Issue>, key: &str| match p_num(&p, key) {
            Ok(v) if v.is_finite() && v >= 0.0 => {}
            Ok(v) => err(out, c.id, format!("'{key}' must not be negative (got {v})")),
            Err(e) => err(out, c.id, e),
        };

        match c.kind.as_str() {
            RF_CAVITY_3D => {
                for k in ["dim_a", "dim_b", "dim_d", "radius", "height", "eps_r", "f_start", "f_stop", "beta_c", "c_th", "t_amb", "t_end"] {
                    check_pos(out, k);
                }
                for k in ["tan_delta", "sigma_wall", "p_in_w", "g_th"] {
                    check_nonneg(out, k);
                }
                if p_int(&p, "n_modes").unwrap_or(0) < 1 {
                    err(out, c.id, "'n_modes' must be at least 1".into());
                }
                if p_int(&p, "mesh_n").unwrap_or(0) < 2 {
                    err(out, c.id, "'mesh_n' must be at least 2".into());
                }
                if p_int(&p, "n_freq").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_freq' must be at least 2".into());
                }
                if let (Ok(f0), Ok(f1)) = (p_num(&p, "f_start"), p_num(&p, "f_stop"))
                    && f1 <= f0
                {
                    err(out, c.id, "'f_stop' must be strictly greater than 'f_start'".into());
                }
            }
            RF_FDTD_3D => {
                for k in [
                    "width_a",
                    "height_b",
                    "length_l",
                    "slab_eps_r",
                    "patch_w",
                    "patch_l",
                    "sub_h",
                    "sub_eps_r",
                    "z0_ohm",
                    "f_start",
                    "f_stop",
                    "cells_per_lambda",
                ] {
                    check_pos(out, k);
                }
                for k in ["slab_sigma", "slab_length", "sub_tan_d"] {
                    check_nonneg(out, k);
                }
                if let (Ok(f0), Ok(f1)) = (p_num(&p, "f_start"), p_num(&p, "f_stop"))
                    && f1 <= f0
                {
                    err(out, c.id, "'f_stop' must be strictly greater than 'f_start'".into());
                }
                if p_int(&p, "n_freq").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_freq' must be at least 2".into());
                }
                if p_int(&p, "n_steps").unwrap_or(0) < 50 {
                    err(out, c.id, "'n_steps' must be at least 50".into());
                }
                if let (Ok(sl), Ok(len)) = (p_num(&p, "slab_length"), p_num(&p, "length_l"))
                    && p_choice(&p, "mode").starts_with("Waveguide")
                    && sl >= 0.85 * len
                {
                    err(out, c.id, "'slab_length' must be less than 85% of 'length_l' for waveguide ports".into());
                }
            }
            RF_EM_2D => {
                for k in ["freq_hz", "period_y", "length_x", "slab_thick", "eps_r", "sheet_rs_ohm", "radius_inner", "radius_outer"] {
                    check_pos(out, k);
                }
                check_nonneg(out, "tan_delta");
                if let Ok(th) = p_num(&p, "theta_inc_deg")
                    && (!th.is_finite() || th.abs() >= 85.0)
                {
                    err(out, c.id, "'theta_inc_deg' must satisfy |theta_inc_deg| < 85 deg".into());
                }
                if let (Ok(ri), Ok(ro)) = (p_num(&p, "radius_inner"), p_num(&p, "radius_outer"))
                    && ro <= ri
                {
                    err(out, c.id, "'radius_outer' must be strictly greater than 'radius_inner'".into());
                }
                if p_int(&p, "nx").unwrap_or(0) < 4 || p_int(&p, "ny").unwrap_or(0) < 3 {
                    err(out, c.id, "'nx' must be >= 4 and 'ny' must be >= 3".into());
                }
                let dg = p_int(&p, "dg_order").unwrap_or(0);
                if !(1..=2).contains(&dg) {
                    err(out, c.id, "'dg_order' must be 1 or 2".into());
                }
                if p_int(&p, "n_modes").unwrap_or(0) < 1 {
                    err(out, c.id, "'n_modes' must be at least 1".into());
                }
            }
            RF_ANTENNA => {
                for k in ["freq_hz", "length_m", "wire_radius_m", "spacing_lambda", "plate_w", "plate_h", "radius_m", "z0_ohm"] {
                    check_pos(out, k);
                }
                if p_int(&p, "n_elements").unwrap_or(0) < 1 {
                    err(out, c.id, "'n_elements' must be at least 1".into());
                }
                if p_int(&p, "n_segments").unwrap_or(0) < 4 {
                    err(out, c.id, "'n_segments' must be at least 4".into());
                }
                if let Ok(st) = p_num(&p, "steer_deg")
                    && (!st.is_finite() || st.abs() > 85.0)
                {
                    err(out, c.id, "'steer_deg' must lie within [-85, 85] deg".into());
                }
            }
            RF_TLINE => {
                for k in [
                    "freq_hz",
                    "f_start",
                    "f_stop",
                    "z0_ohm",
                    "length_m",
                    "eps_r",
                    "sigma_cond",
                    "r_inner",
                    "r_outer",
                    "trace_w",
                    "sub_h",
                    "r_load_ohm",
                    "v_source_v",
                    "t_end_s",
                ] {
                    check_pos(out, k);
                }
                for k in ["tan_delta", "r_source_ohm", "c_load_f"] {
                    check_nonneg(out, k);
                }
                if let (Ok(f0), Ok(f1)) = (p_num(&p, "f_start"), p_num(&p, "f_stop"))
                    && f1 <= f0
                {
                    err(out, c.id, "'f_stop' must be strictly greater than 'f_start'".into());
                }
                if let (Ok(ri), Ok(ro)) = (p_num(&p, "r_inner"), p_num(&p, "r_outer"))
                    && ro <= ri
                {
                    err(out, c.id, "'r_outer' must be strictly greater than 'r_inner'".into());
                }
                if p_int(&p, "n_freq").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_freq' must be at least 2".into());
                }
            }
            RF_MICROWAVE_HEATING => {
                for k in [
                    "freq_hz",
                    "slab_thick_m",
                    "area_m2",
                    "eps_r",
                    "rho",
                    "cp",
                    "k_th",
                    "t_init_k",
                    "t_amb_k",
                    "t_end_s",
                    "t_setpoint_k",
                ] {
                    check_pos(out, k);
                }
                for k in ["p_in_w", "tan_delta", "h_conv", "pid_kp", "pid_ki"] {
                    check_nonneg(out, k);
                }
                if let Ok(em) = p_num(&p, "emissivity")
                    && (!em.is_finite() || !(0.0..=1.0).contains(&em))
                {
                    err(out, c.id, "'emissivity' must lie in [0, 1]".into());
                }
                if p_int(&p, "n_steps").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_steps' must be at least 2".into());
                }
                if p_int(&p, "nx").unwrap_or(0) < 6 {
                    err(out, c.id, "'nx' must be at least 6".into());
                }
            }
            _ => {}
        }
    }
}

// =================================================================================================
// Result helper utilities
// =================================================================================================

#[inline]
fn mag_to_db(m: f64) -> f64 {
    20.0 * m.max(1.0e-12).log10()
}

fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let n = n.max(2);
    (0..n).map(|i| start + (stop - start) * (i as f64) / ((n - 1) as f64)).collect()
}

fn push_metric(res: &mut CaseResult, comp: &str, name: impl Into<String>, value: f64, unit: &str) {
    res.metrics.push((comp.to_string(), name.into(), value, unit.to_string()));
}

fn push_scalar_channel(res: &mut CaseResult, comp: &str, name: &str, unit: &str, value: f64) {
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    let n = res.time.len();
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(vec![value; n]);
}

fn push_series(res: &mut CaseResult, comp: &str, name: &str, unit: &str, t: &[f64], y: &[f64]) {
    if t.is_empty() || y.is_empty() {
        return;
    }
    if res.time.is_empty() {
        res.time = t.to_vec();
    }
    let n = res.time.len();
    let data = if n == y.len() {
        y.to_vec()
    } else {
        let mut v = y.to_vec();
        v.resize(n, *y.last().unwrap_or(&f64::NAN));
        v
    };
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(data);
}

fn push_curve(
    res: &mut CaseResult,
    comp: &str,
    name: impl Into<String>,
    x_name: &str,
    x_unit: &str,
    unit: &str,
    x: Vec<f64>,
    y: Vec<f64>,
) {
    if x.len() < 2 || x.len() != y.len() {
        return;
    }
    res.curves.push(Curve {
        comp: comp.into(),
        name: name.into(),
        x_name: x_name.into(),
        x_unit: x_unit.into(),
        unit: unit.into(),
        x,
        y,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    });
}

/// Emits complex S-parameter magnitude/phase spectra (`|S{r}{c}|` [dB] and `arg(S{r}{c})` [deg],
/// 1-based `r, c in 1..=N`) into `res.spectra` and records reference impedance metric `"Z0"` [Ohm]
/// (when not already present for `comp`) for multi-port Touchstone `.sNp` export and Smith plots.
pub(crate) fn push_s_matrix_spectra(
    res: &mut CaseResult,
    comp: &str,
    freqs: &[f64],
    s_mats: &[NPortMatrix],
    z0: f64,
) {
    if freqs.is_empty() || s_mats.len() != freqs.len() {
        return;
    }
    let n_ports = s_mats[0].n_ports;
    if n_ports == 0 || s_mats.iter().any(|m| m.n_ports != n_ports) {
        return;
    }
    for r in 0..n_ports {
        for c in 0..n_ports {
            let mut mag_db = Vec::with_capacity(freqs.len());
            let mut ph_deg = Vec::with_capacity(freqs.len());
            for m in s_mats {
                let s = m.get(r, c);
                mag_db.push(mag_to_db(s.norm()));
                ph_deg.push(s.arg().to_degrees());
            }
            res.spectra.push(Spectrum {
                comp: comp.into(),
                name: format!("|S{}{}|", r + 1, c + 1),
                unit: "dB".into(),
                freq: freqs.to_vec(),
                data: mag_db,
            });
            res.spectra.push(Spectrum {
                comp: comp.into(),
                name: format!("arg(S{}{})", r + 1, c + 1),
                unit: "deg".into(),
                freq: freqs.to_vec(),
                data: ph_deg,
            });
        }
    }
    let has_z0_metric = res
        .metrics
        .iter()
        .any(|(mc, mn, _, _)| mc == comp && mn == "Z0");
    if !has_z0_metric && z0.is_finite() && z0 > 0.0 {
        push_metric(res, comp, "Z0", z0, "Ohm");
    }
}

/// Builds a 2D structured nodal [`PdeFieldViz`] from `(x_coords, y_coords)` with row-major
/// indexing `vals[ix * ny_nodes + iy]`.
fn push_structured_nodal_field(
    res: &mut CaseResult,
    comp: &str,
    field: &str,
    unit: &str,
    axis: &str,
    t_val: f64,
    label: String,
    x_coords: &[f64],
    y_coords: &[f64],
    vals: &[f32],
) {
    let nnx = x_coords.len();
    let nny = y_coords.len();
    if nnx < 2 || nny < 2 || vals.len() != nnx * nny {
        return;
    }
    let mut nodes = Vec::with_capacity(nnx * nny);
    for &x in x_coords {
        for &y in y_coords {
            nodes.push([x as f32, y as f32]);
        }
    }
    let mut tris = Vec::with_capacity(2 * (nnx - 1) * (nny - 1));
    for ix in 0..(nnx - 1) {
        for iy in 0..(nny - 1) {
            let n00 = (ix * nny + iy) as u32;
            let n10 = ((ix + 1) * nny + iy) as u32;
            let n11 = ((ix + 1) * nny + iy + 1) as u32;
            let n01 = (ix * nny + iy + 1) as u32;
            tris.push([n00, n10, n11]);
            tris.push([n00, n11, n01]);
        }
    }
    let x0 = x_coords[0] as f32;
    let x1 = x_coords.last().copied().unwrap_or(x_coords[0]) as f32;
    let y0 = y_coords[0] as f32;
    let y1 = y_coords.last().copied().unwrap_or(y_coords[0]) as f32;
    res.pde_fields.push(PdeFieldViz {
        comp: comp.into(),
        field: field.into(),
        unit: unit.into(),
        axis: axis.into(),
        nodes,
        tris,
        outline: vec![[[x0, y0], [x1, y0]], [[x1, y0], [x1, y1]], [[x1, y1], [x0, y1]], [[x0, y1], [x0, y0]]],
        frames: vec![PdeFrame { t: t_val, label, values: vals.to_vec() }],
    });
}

/// Evaluates lumped thermal capacity `C_th` [J/K] from a wired `th_mass` component.
fn eval_th_mass_capacity(project: &Project, case: usize, comp: &Component) -> Option<f64> {
    let mode = analysis_map::eval_comp_choice(project, case, comp, "mode");
    let c = if mode.starts_with("Mass") {
        let m = analysis_map::eval_fn0(project, case, comp, "m")?;
        let cp = analysis_map::eval_fn0(project, case, comp, "cp")?;
        m * cp
    } else {
        analysis_map::eval_fn0(project, case, comp, "c")?
    };
    (c.is_finite() && c > 0.0).then_some(c)
}

/// Evaluates peak source amplitude [V] from a wired `el_vsource` component.
fn eval_vsource_amp(project: &Project, case: usize, comp: &Component) -> Option<f64> {
    let wave = analysis_map::eval_comp_choice(project, case, comp, "wave");
    let v = if wave == "Sine" {
        analysis_map::eval_fn0(project, case, comp, "amp")
    } else {
        analysis_map::eval_fn0(project, case, comp, "dc").or_else(|| analysis_map::eval_fn0(project, case, comp, "amp"))
    };
    v.filter(|&x| x.is_finite() && x.abs() > 0.0).map(|x| x.abs())
}

fn sanitize_spice_name(s: &str) -> String {
    let mut out: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    if out.is_empty() {
        out.push_str("RF_LINE");
    }
    out
}

// =================================================================================================
// 1. `rf_cavity_3d` executor
// =================================================================================================

fn run_rf_cavity_3d(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let cp = RfCavity3dParams::try_read(p)?;

    let mut dim_a = cp.dim_a;
    let mut dim_b = cp.dim_b;
    let mut dim_d = cp.dim_d;
    let mut radius = cp.radius;
    let mut height = cp.height;
    let mut eps_r = cp.eps_r;
    let tan_delta = cp.tan_delta;
    let mut sigma_wall = cp.sigma_wall;
    let mut sigma_overridden = analysis_map::has_non_default_param(p.comp, "sigma_wall");
    let mut wall_cte_override: Option<f64> = None;
    let mut c_th = cp.c_th;
    let mut g_th = cp.g_th;
    let mut t_amb = cp.t_amb;
    let mut tuner_on = cp.tuner_on;
    let mut tuner_kp = 0.8_f64;
    let mut tuner_ki = 0.2_f64;

    // Model-map imports from `part`
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell", "body"]);
    if let Some(part) = parts.first().copied() {
        if let Some([lx, ly, lz]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "dim_a") && lx > 1e-4 {
                dim_a = lx;
            }
            if !analysis_map::is_param_driven(p.comp, "dim_b") && ly > 1e-4 {
                dim_b = ly;
            }
            if !analysis_map::is_param_driven(p.comp, "dim_d") && lz > 1e-4 {
                dim_d = lz;
            }
        }
        if let Some((r_c, h_c)) = analysis_map::part_cylinder_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "radius") && r_c > 1e-4 {
                radius = r_c;
            }
            if !analysis_map::is_param_driven(p.comp, "height") && h_c > 1e-4 {
                height = h_c;
            }
        }
        if !analysis_map::is_param_driven(p.comp, "eps_r")
            && let Some(er) = analysis_map::eval_part_material(p.project, p.case, part, "eps_r")
            && er > 0.0
        {
            eps_r = er;
        }
        if !analysis_map::is_param_driven(p.comp, "sigma_wall")
            && let Some(sg) = analysis_map::eval_part_material(p.project, p.case, part, "sigma_el")
            && sg > 1.0e3
        {
            sigma_wall = sg;
            sigma_overridden = true;
        }
        if let Some(cte) = analysis_map::eval_part_material(p.project, p.case, part, "alpha")
            && cte > 0.0
        {
            wall_cte_override = Some(cte);
        }
    }

    // Model-map imports from `heat`
    let heat_comps = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["heat"],
        &["th_mass", "th_convection", "th_temperature", "th_conduction", "temperature_bc", "convection_bc"],
    );
    for hc in &heat_comps {
        match hc.kind.as_str() {
            "th_mass" => {
                if !analysis_map::is_param_driven(p.comp, "c_th")
                    && let Some(c_val) = eval_th_mass_capacity(p.project, p.case, hc)
                {
                    c_th = c_val;
                }
            }
            "th_convection" | "th_conduction" => {
                if !analysis_map::is_param_driven(p.comp, "g_th")
                    && let Some(ua) = analysis_map::eval_thermal_ua(p.project, p.case, hc)
                {
                    g_th = ua;
                }
                if !analysis_map::is_param_driven(p.comp, "t_amb")
                    && let Some(t) = analysis_map::eval_comp_temp(p.project, p.case, hc)
                {
                    t_amb = t;
                }
            }
            "th_temperature" | "temperature_bc" | "convection_bc" => {
                if !analysis_map::is_param_driven(p.comp, "t_amb")
                    && let Some(t) = analysis_map::eval_comp_temp(p.project, p.case, hc)
                {
                    t_amb = t;
                }
            }
            _ => {}
        }
    }

    // Model-map imports from `signal` (`ctl_pid`)
    let pid_comps = analysis_map::connected_by_kinds(p.project, p.comp.id, &["signal"], &["ctl_pid"]);
    if let Some(pid) = pid_comps.first().copied() {
        if !analysis_map::is_param_driven(p.comp, "tuner_on") {
            tuner_on = true;
        }
        if let Some(kp) = analysis_map::eval_explicit_num(p.project, p.case, pid, "kp")
            && kp >= 0.0
        {
            tuner_kp = kp;
        }
        if let Some(ki) = analysis_map::eval_explicit_num(p.project, p.case, pid, "ki")
            && ki >= 0.0
        {
            tuner_ki = ki;
        }
    }

    let is_pec = cp.wall_material.starts_with("PEC") || sigma_wall <= 0.0;
    let mut wall_mat = match cp.wall_material.as_str() {
        "Aluminum" => RfMaterial::aluminum(),
        "Silver" => RfPreset::Silver.material(),
        _ => RfMaterial::copper(),
    };
    if !is_pec && (cp.wall_material == "Copper" || sigma_overridden) {
        wall_mat.sigma_s_m = sigma_wall;
    }
    if let Some(cte) = wall_cte_override {
        wall_mat.temp_law.cte_1_k = cte;
    }
    let sigma_eff = if is_pec { 0.0 } else { wall_mat.sigma_at(t_amb) };

    let fill_mat = if (eps_r - 1.0).abs() <= 1e-12 && tan_delta <= 0.0 {
        RfMaterial::vacuum()
    } else {
        RfMaterial::dielectric("CavityFill", eps_r, tan_delta, 1.2, 1005.0, 0.026)
    };

    if cp.study_mode.starts_with("Driven") {
        // Driven rectangular waveguide S-parameter sweep with Loewner-AAA AFS
        let nx = cp.mesh_n.clamp(2, 6) as usize;
        let ny = (nx / 2).max(2);
        let nz = (nx + 1).clamp(3, 8);
        let mesh = RfTetMesh::rectangular_box(dim_a, dim_b, dim_d, nx, ny, nz)?;

        let mut regions = BTreeMap::new();
        regions.insert(0, RfRegionSpec::new(fill_mat.clone(), t_amb));

        let n_dense = cp.n_freq.clamp(5, 201) as usize;
        let afs_cfg = AfsConfig {
            f_start_hz: cp.f_start,
            f_stop_hz: cp.f_stop,
            n_dense,
            log_spacing: false,
            min_samples: 5.min(n_dense),
            max_samples: 14.min(n_dense),
            tol: 2.0e-3,
            max_order: 12,
        };
        let mut eval_count = 0usize;
        let afs = adaptive_frequency_sweep(&afs_cfg, |freq| {
            if cancel.load(Ordering::Relaxed) {
                return Err(STOPPED.into());
            }
            eval_count += 1;
            let eps_c = fill_mat.eps_r_eff(freq, t_amb);
            let mut bcs = BTreeMap::new();
            if !is_pec {
                let ibc = RfBoundaryBc::impedance_from_material(&wall_mat, freq, t_amb);
                for tag in [FACE_X_MIN, FACE_X_MAX, FACE_Y_MIN, FACE_Y_MAX] {
                    bcs.insert(tag, ibc.clone());
                }
            }
            bcs.insert(
                FACE_Z_MIN,
                RfBoundaryBc::WaveguideTe10Port {
                    port_id: 0,
                    origin: [0.5 * dim_a, 0.5 * dim_b, 0.0],
                    u_dir: [1.0, 0.0, 0.0],
                    v_dir: [0.0, 1.0, 0.0],
                    width_a: dim_a,
                    height_b: dim_b,
                    eps_r: eps_c,
                    mu_r: C64::new(1.0, 0.0),
                    incident_amp: C64::new(1.0, 0.0),
                },
            );
            bcs.insert(
                FACE_Z_MAX,
                RfBoundaryBc::WaveguideTe10Port {
                    port_id: 1,
                    origin: [0.5 * dim_a, 0.5 * dim_b, dim_d],
                    u_dir: [1.0, 0.0, 0.0],
                    v_dir: [0.0, 1.0, 0.0],
                    width_a: dim_a,
                    height_b: dim_b,
                    eps_r: eps_c,
                    mu_r: C64::new(1.0, 0.0),
                    incident_amp: C64::new(0.0, 0.0),
                },
            );
            let opts = DrivenOptions {
                freq_hz: freq,
                regions: regions.clone(),
                bcs,
                interior_tbcs: Vec::new(),
                vol_source: None,
                extract_full_s_matrix: true,
            };
            let sol = solve_driven_3d(&mesh, &opts)?;
            progress((eval_count as f32 / afs_cfg.max_samples.max(1) as f32).min(0.95));
            Ok(vec![
                sol.s_matrix[0][0],
                sol.s_matrix[0][1],
                sol.s_matrix[1][0],
                sol.s_matrix[1][1],
            ])
        })?;

        let s11_db: Vec<f64> = afs.responses.iter().map(|r| mag_to_db(r[0].norm())).collect();
        let s21_db: Vec<f64> = afs.responses.iter().map(|r| mag_to_db(r[2].norm())).collect();
        let s_mats: Vec<NPortMatrix> = afs
            .responses
            .iter()
            .map(|r| NPortMatrix {
                n_ports: 2,
                data: vec![r[0], r[1], r[2], r[3]],
                z0: vec![50.0, 50.0],
            })
            .collect();
        let mid = afs.freqs_hz.len() / 2;
        let fc_te10 = C0 / (2.0 * dim_a * eps_r.sqrt());

        push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", afs.freqs_hz.clone(), s11_db.clone());
        push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", afs.freqs_hz.clone(), s21_db.clone());
        push_s_matrix_spectra(res, comp, &afs.freqs_hz, &s_mats, 50.0);

        push_metric(res, comp, "AFS full-wave evals", afs.n_evals as f64, "-");
        push_metric(res, comp, "AFS speedup", afs.speedup, "-");
        push_metric(res, comp, "mid-band |S11|", s11_db[mid], "dB");
        push_metric(res, comp, "mid-band |S21|", s21_db[mid], "dB");
        push_metric(res, comp, "TE10 cutoff frequency", fc_te10, "Hz");

        push_scalar_channel(res, comp, "mid-band |S11|", "dB", s11_db[mid]);
        push_scalar_channel(res, comp, "mid-band |S21|", "dB", s21_db[mid]);

        log(format!(
            "{comp}: 3D H(curl) driven waveguide AFS ({} full-wave evals -> {} points, {:.2}x speedup): mid |S11| = {:.2} dB, |S21| = {:.2} dB",
            afs.n_evals, afs.freqs_hz.len(), afs.speedup, s11_db[mid], s21_db[mid]
        ));
    } else if cp.study_mode.starts_with("Thermal") {
        // Two-way thermal-structural Slater cavity detuning
        let n_m = cp.mesh_n.clamp(2, 7) as usize;
        let geometry = match cp.geometry.as_str() {
            "Cylindrical" => {
                let nr = n_m.clamp(2, 7);
                let ntheta = (nr * 4).clamp(12, 28);
                let nz = ((height / (radius / nr as f64)).round().clamp(3.0, 8.0) as usize)
                    .max(n_m.clamp(3, 6));
                CavityGeometry::Cylindrical {
                    radius_m: radius,
                    height_m: height,
                    nr,
                    ntheta,
                    nz,
                }
            }
            "Spherical" => CavityGeometry::Spherical {
                radius_m: radius,
                n_subdiv: 1,
                nr: 2,
            },
            _ => CavityGeometry::Rectangular {
                a_m: dim_a,
                b_m: dim_b,
                d_m: dim_d,
                nx: n_m,
                ny: (n_m / 2).max(2),
                nz: n_m,
            },
        };
        let mut det_mat = wall_mat.clone();
        if det_mat.sigma_s_m <= 0.0 {
            det_mat = RfMaterial::copper();
        }
        let dt_s = (cp.t_end / 40.0).max(1.0e-3);
        let cfg = CavityDetuningConfig {
            geometry,
            wall_material: det_mat,
            p_in_w: cp.p_in_w,
            beta_c: cp.beta_c,
            f_drive_hz: None,
            c_th_j_k: c_th,
            g_th_w_k: g_th,
            temp_ref_k: t_amb,
            temp_init_k: t_amb,
            temp_amb_k: t_amb,
            t_end_s: cp.t_end,
            dt_s,
            tuner: CavityTunerConfig {
                enabled: tuner_on,
                kp_hz_per_hz: tuner_kp,
                ki_hz_per_hz_s: tuner_ki,
                max_shift_hz: 5.0e6,
            },
        };
        let det = solve_rf_thermal_structural_detuning(&cfg)?;
        let t_final = det.temp_k.last().copied().unwrap_or(t_amb);
        let df_final = det.delta_f_hz.last().copied().unwrap_or(0.0);
        let q_final = det.q_factor.last().copied().unwrap_or(det.q0_ref);

        push_series(res, comp, "temperature", "K", &det.times_s, &det.temp_k);
        push_series(res, comp, "frequency shift", "Hz", &det.times_s, &det.delta_f_hz);
        push_series(res, comp, "Q factor", "-", &det.times_s, &det.q_factor);
        push_series(res, comp, "|S11|", "dB", &det.times_s, &det.s11_db);

        push_curve(res, comp, "temperature (K)", "time", "s", "K", det.times_s.clone(), det.temp_k.clone());
        push_curve(res, comp, "frequency shift (Hz)", "time", "s", "Hz", det.times_s.clone(), det.delta_f_hz.clone());
        push_curve(res, comp, "Q factor", "time", "s", "-", det.times_s.clone(), det.q_factor.clone());
        push_curve(res, comp, "|S11| (dB)", "time", "s", "dB", det.times_s.clone(), det.s11_db.clone());

        push_metric(res, comp, "resonant frequency", det.f0_hz, "Hz");
        push_metric(res, comp, "quality factor Q", q_final, "-");
        push_metric(res, comp, "df/dT sensitivity", det.df_dt_hz_per_k, "Hz/K");
        push_metric(res, comp, "final frequency shift", df_final, "Hz");
        push_metric(res, comp, "final temperature", t_final, "K");
        push_metric(res, comp, "energy balance error", det.energy_balance_rel_err, "-");

        log(format!(
            "{comp}: 3D cavity thermal detuning ({}, tuner={}): f0 = {:.4} GHz, df/dT = {:.1} Hz/K, dT = {:.2} K, df_end = {:.1} kHz",
            cp.geometry,
            tuner_on,
            det.f0_hz * 1e-9,
            det.df_dt_hz_per_k,
            t_final - t_amb,
            df_final * 1e-3
        ));
    } else {
        // Eigenmodes & Q (Lossy IBC)
        let n_m = cp.mesh_n.clamp(2, 7) as usize;
        let (mesh, wall_face_tags, (f_ana_air, q_ana_c)) = match cp.geometry.as_str() {
            "Cylindrical" => {
                let nr = n_m.clamp(2, 7);
                let nt = (nr * 4).clamp(12, 28);
                let nz = ((height / (radius / nr as f64)).round().clamp(3.0, 8.0) as usize)
                    .max(n_m.clamp(3, 6));
                let m = RfTetMesh::cylinder(radius, height, nr, nt, nz)?;
                let ana = analytic_cyl_cavity_tm010(radius, height, sigma_eff);
                (m, vec![FACE_CYL_WALL, FACE_CYL_BOTTOM, FACE_CYL_TOP], ana)
            }
            "Spherical" => {
                let n_subdiv = (n_m / 3).clamp(1, 2);
                let nr = (n_m / 2).clamp(2, 3);
                let m = RfTetMesh::sphere_with_shells(radius, n_subdiv, nr)?;
                let ana = analytic_sphere_cavity_tm011(radius, sigma_eff);
                (m, vec![FACE_SPHERE_SHELL], ana)
            }
            _ => {
                let nx = n_m;
                let ny = (nx / 2).max(2);
                let nz = nx;
                let m = RfTetMesh::rectangular_box(dim_a, dim_b, dim_d, nx, ny, nz)?;
                let ana = analytic_rect_cavity_te101(dim_a, dim_b, dim_d, sigma_eff);
                (
                    m,
                    vec![FACE_X_MIN, FACE_X_MAX, FACE_Y_MIN, FACE_Y_MAX, FACE_Z_MIN, FACE_Z_MAX],
                    ana,
                )
            }
        };

        let mut regions = BTreeMap::new();
        regions.insert(0, RfRegionSpec::new(fill_mat, t_amb));

        let mut wall_tags = BTreeMap::new();
        if !is_pec {
            for tag in wall_face_tags {
                wall_tags.insert(tag, wall_mat.clone());
            }
        }
        let opts = CavityOptions {
            n_modes: cp.n_modes.clamp(1, 6) as usize,
            target_freq_hz: None,
            wall_tags,
            pmc_tags: Vec::new(),
            temp_k: t_amb,
            tol: 1.0e-8,
            max_iter: 250,
            refine_complex_q: false,
        };
        let eig = solve_cavity_eigenmodes(&mesh, &regions, &opts)?;
        let m0 = eig.modes.first().ok_or_else(|| format!("{comp}: no physical cavity eigenmode found"))?;

        let f_ana = f_ana_air / eps_r.sqrt();
        // Analytic wall Q scales with f^{-1/2} (R_s ~ sqrt(f)) and eps_r; combine with Q_d = 1 / tan_delta.
        let q_c_scaled = if q_ana_c.is_finite() { q_ana_c / eps_r.powf(0.25) } else { f64::INFINITY };
        let q_d_ana = if tan_delta > 0.0 { 1.0 / tan_delta } else { f64::INFINITY };
        let inv_q_ana = (if q_c_scaled.is_finite() { 1.0 / q_c_scaled } else { 0.0 })
            + (if q_d_ana.is_finite() { 1.0 / q_d_ana } else { 0.0 });
        let q_ana = if inv_q_ana > 0.0 { 1.0 / inv_q_ana } else { 1.0e9 };
        let q_num = if m0.q_total.is_finite() { m0.q_total } else { 1.0e9 };

        push_metric(res, comp, "resonant frequency", m0.freq_hz, "Hz");
        push_metric(res, comp, "quality factor Q", q_num, "-");
        push_metric(res, comp, "analytic resonant frequency", f_ana, "Hz");
        push_metric(res, comp, "analytic Q", q_ana, "-");

        push_scalar_channel(res, comp, "resonant frequency", "Hz", m0.freq_hz);
        push_scalar_channel(res, comp, "quality factor Q", "-", q_num);

        if eig.modes.len() >= 2 {
            let idx: Vec<f64> = (1..=eig.modes.len()).map(|i| i as f64).collect();
            let freqs: Vec<f64> = eig.modes.iter().map(|m| m.freq_hz).collect();
            let qs: Vec<f64> = eig.modes.iter().map(|m| if m.q_total.is_finite() { m.q_total } else { 1.0e9 }).collect();
            push_curve(res, comp, "eigenmode frequency (Hz)", "mode", "-", "Hz", idx.clone(), freqs);
            push_curve(res, comp, "Q factor", "mode", "-", "-", idx, qs);
        }

        let rel_err_pct = 100.0 * (m0.freq_hz - f_ana).abs() / f_ana.max(1.0);
        log(format!(
            "{comp}: 3D H(curl) {} cavity ({} tets, {} free edges): f0 = {:.4} GHz (analytic {:.4} GHz, err {:.2}%), Q = {:.0}",
            cp.geometry,
            mesh.tets.len(),
            eig.n_free_edges,
            m0.freq_hz * 1e-9,
            f_ana * 1e-9,
            rel_err_pct,
            q_num
        ));
    }

    progress(1.0);
    Ok(())
}

// =================================================================================================
// 2. `rf_fdtd_3d` executor
// =================================================================================================

fn run_rf_fdtd_3d(
    p: &P<'_>,
    res: &mut CaseResult,
    _cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let fp = RfFdtd3dParams::try_read(p)?;

    let mut width_a = fp.width_a;
    let mut height_b = fp.height_b;
    let mut length_l = fp.length_l;
    let mut slab_eps_r = fp.slab_eps_r;
    let mut slab_sigma = fp.slab_sigma;
    let mut slab_length = fp.slab_length;
    let mut z0_ohm = fp.z0_ohm;
    let mut v_amp = 1.0_f64;

    // Model-map imports from `part`
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell", "body"]);
    for part in &parts {
        let nm = part.name.to_ascii_lowercase();
        let eps_opt = analysis_map::eval_part_material(p.project, p.case, part, "eps_r").filter(|&v| v > 0.0);
        let is_slab = nm.contains("slab") || nm.contains("dielectric") || eps_opt.is_some_and(|e| e > 1.01);
        if is_slab {
            if let Some(er) = eps_opt
                && !analysis_map::is_param_driven(p.comp, "slab_eps_r")
            {
                slab_eps_r = er;
            }
            if !analysis_map::is_param_driven(p.comp, "slab_sigma")
                && let Some(sg) = analysis_map::eval_part_material(p.project, p.case, part, "sigma_el")
                && sg >= 0.0
            {
                slab_sigma = sg;
            }
            if !analysis_map::is_param_driven(p.comp, "slab_length")
                && let Some([bx, _, _]) = analysis_map::part_bbox_dims(p.project, p.case, part)
                && bx > 1e-5
                && bx < 0.8 * length_l
            {
                slab_length = bx;
            }
        } else if let Some([bx, by, bz]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "length_l") && bx > 1e-4 {
                length_l = bx;
            }
            if !analysis_map::is_param_driven(p.comp, "width_a") && by > 1e-4 {
                width_a = by;
            }
            if !analysis_map::is_param_driven(p.comp, "height_b") && bz > 1e-4 {
                height_b = bz;
            }
        }
    }

    // Model-map imports from `port` (`el_resistor`, `el_vsource`)
    let port_comps = analysis_map::connected_by_kinds(p.project, p.comp.id, &["port"], &["el_resistor", "el_vsource"]);
    for pc in &port_comps {
        match pc.kind.as_str() {
            "el_resistor" => {
                if !analysis_map::is_param_driven(p.comp, "z0_ohm")
                    && let Some(r) = analysis_map::eval_fn0(p.project, p.case, pc, "r")
                    && r > 0.0
                {
                    z0_ohm = r;
                }
            }
            "el_vsource" => {
                if let Some(a) = eval_vsource_amp(p.project, p.case, pc) {
                    v_amp = a;
                }
            }
            _ => {}
        }
    }

    let n_freq = fp.n_freq.clamp(2, 201) as usize;
    let freqs = linspace(fp.f_start, fp.f_stop, n_freq);
    let cpl = fp.cells_per_lambda.clamp(8.0, 24.0);

    match fp.mode.as_str() {
        "Microstrip Patch Antenna" => {
            // When user keeps default X-band waveguide sweep limits, let the patch solver auto-span
            // around its Hammerstad resonant frequency; otherwise honor custom f_start..f_stop.
            let custom_sweep = analysis_map::has_non_default_param(p.comp, "f_start")
                || analysis_map::has_non_default_param(p.comp, "f_stop");
            let patch_freqs: Vec<f64> = if custom_sweep { freqs } else { Vec::new() };
            let custom_cpl = analysis_map::has_non_default_param(p.comp, "cells_per_lambda");
            let custom_steps = analysis_map::has_non_default_param(p.comp, "n_steps");
            let r = run_fdtd_patch_antenna_with_options(
                fp.patch_w,
                fp.patch_l,
                fp.sub_h,
                fp.sub_eps_r,
                fp.sub_tan_d,
                fp.feed_offset_y,
                z0_ohm,
                &patch_freqs,
                custom_cpl.then_some(cpl),
                custom_steps.then_some(fp.n_steps.clamp(300, 20_000) as usize),
            );
            let s_mats: Vec<NPortMatrix> = r
                .s11
                .iter()
                .map(|&s11| NPortMatrix {
                    n_ports: 1,
                    data: vec![s11],
                    z0: vec![z0_ohm],
                })
                .collect();
            push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), r.s11_db.clone());
            push_s_matrix_spectra(res, comp, &r.freqs_hz, &s_mats, z0_ohm);
            push_curve(
                res,
                comp,
                "E-plane directivity (dBi)",
                "angle",
                "deg",
                "dBi",
                r.e_plane_cut.angles_deg.clone(),
                r.e_plane_cut.directivity_dbi.clone(),
            );
            push_curve(
                res,
                comp,
                "H-plane directivity (dBi)",
                "angle",
                "deg",
                "dBi",
                r.h_plane_cut.angles_deg.clone(),
                r.h_plane_cut.directivity_dbi.clone(),
            );
            push_curve(res, comp, "port voltage (V)", "time", "s", "V", r.time_s.clone(), r.port_voltage_v.clone());
            push_series(res, comp, "port voltage", "V", &r.time_s, &r.port_voltage_v);

            push_metric(res, comp, "resonant frequency", r.f_res_hz, "Hz");
            push_metric(res, comp, "min |S11|", r.s11_min_db, "dB");
            push_metric(res, comp, "peak directivity", r.peak_directivity_dbi, "dBi");
            push_metric(res, comp, "radiation efficiency", r.radiation_efficiency, "-");
            push_metric(res, comp, "peak realized gain", r.peak_realized_gain_dbi, "dBi");

            log(format!(
                "{comp}: 3D FDTD microstrip patch ({} steps): f_res = {:.3} GHz, min |S11| = {:.2} dB, D_max = {:.2} dBi, eta_rad = {:.1}%",
                r.steps_run,
                r.f_res_hz * 1e-9,
                r.s11_min_db,
                r.peak_directivity_dbi,
                100.0 * r.radiation_efficiency
            ));
        }
        "Cavity FFT Resonance" => {
            let steps = fp.n_steps.clamp(300, 4000) as usize;
            let l_max = width_a.max(height_b).max(length_l).max(1e-4);
            let nx = ((12.0 * width_a / l_max).round() as usize).clamp(6, 16);
            let ny = ((12.0 * height_b / l_max).round() as usize).clamp(6, 16);
            let nz = ((12.0 * length_l / l_max).round() as usize).clamp(6, 16);
            let r = run_fdtd_cavity_resonance(width_a, height_b, length_l, nx, ny, nz, steps);
            let (f_ana, _) = analytic_rect_cavity_te101(width_a, height_b, length_l, 0.0);

            let f_cap = (2.5 * fp.f_stop.max(r.f_peak_hz)).max(1.0);
            let keep = r.freqs_hz.iter().take_while(|&&f| f <= f_cap).count().max(2);
            push_curve(
                res,
                comp,
                "cavity FFT spectrum",
                "frequency",
                "Hz",
                "-",
                r.freqs_hz[..keep].to_vec(),
                r.spectrum[..keep].to_vec(),
            );
            push_curve(res, comp, "port voltage (V)", "time", "s", "V", r.time_s.clone(), r.probe_e.clone());
            push_series(res, comp, "probe E_z", "V/m", &r.time_s, &r.probe_e);

            push_metric(res, comp, "resonant frequency", r.f_peak_hz, "Hz");
            push_metric(res, comp, "analytic resonant frequency", f_ana, "Hz");

            log(format!(
                "{comp}: 3D FDTD cavity FFT ({nx}x{ny}x{nz}, {} steps): f_peak = {:.4} GHz (analytic TE101 = {:.4} GHz)",
                r.steps_run,
                r.f_peak_hz * 1e-9,
                f_ana * 1e-9
            ));
        }
        "1D Dispersive Slab (ADE)" => {
            let f_mid = 0.5 * (fp.f_start + fp.f_stop);
            let slab_mat = match fp.dispersion.as_str() {
                "Debye" => FdtdMaterial {
                    name: "DebyeSlab".into(),
                    eps_r: 2.0,
                    mu_r: 1.0,
                    sigma_e: slab_sigma,
                    sigma_m: 0.0,
                    ade_poles: vec![AdePole::Debye {
                        delta_eps: (slab_eps_r - 2.0).max(0.5),
                        tau_s: 1.0 / (2.0 * PI * f_mid),
                    }],
                    is_pec: false,
                },
                "Drude" => {
                    let wp = 2.0 * PI * 0.65 * fp.f_start;
                    FdtdMaterial {
                        name: "DrudeSlab".into(),
                        eps_r: 1.0,
                        mu_r: 1.0,
                        sigma_e: slab_sigma,
                        sigma_m: 0.0,
                        ade_poles: vec![AdePole::Drude { omega_p_rad_s: wp, gamma_rad_s: 0.25 * wp }],
                        is_pec: false,
                    }
                }
                "Lorentz" => {
                    let w0 = 2.0 * PI * f_mid;
                    FdtdMaterial {
                        name: "LorentzSlab".into(),
                        eps_r: 1.5,
                        mu_r: 1.0,
                        sigma_e: slab_sigma,
                        sigma_m: 0.0,
                        ade_poles: vec![AdePole::Lorentz {
                            delta_eps: (slab_eps_r - 1.5).max(0.5),
                            omega0_rad_s: w0,
                            gamma_rad_s: 0.25 * w0,
                        }],
                        is_pec: false,
                    }
                }
                _ => FdtdMaterial::dielectric("ConstantSlab", slab_eps_r, slab_sigma),
            };
            let thick = slab_length.max(1.0e-3);
            let lam_min = C0 / (fp.f_stop * slab_eps_r.max(1.0).sqrt());
            let dx_m = (lam_min / cpl.max(14.0)).min(thick / 10.0).max(1.0e-5);
            let cfg = Fdtd1dSlabConfig {
                slab_material: slab_mat,
                slab_thickness_m: thick,
                freqs_hz: freqs,
                dx_m,
                cfl: 0.95,
                n_steps: fp.n_steps.clamp(500, 10_000) as usize,
                cpml_cells: 10,
            };
            let r = run_fdtd_1d_dispersive_slab(&cfg);
            let s11_db: Vec<f64> = r.r_complex.iter().map(|c| mag_to_db(c.norm())).collect();
            let s21_db: Vec<f64> = r.t_complex.iter().map(|c| mag_to_db(c.norm())).collect();
            let min_s11 = s11_db.iter().copied().fold(f64::INFINITY, f64::min);

            push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), s11_db);
            push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), s21_db);

            push_metric(res, comp, "min |S11|", min_s11, "dB");
            push_metric(res, comp, "max |R| analytic error", r.max_r_err, "-");
            push_metric(res, comp, "max |T| analytic error", r.max_t_err, "-");
            push_scalar_channel(res, comp, "min |S11|", "dB", min_s11);

            log(format!(
                "{comp}: 1D ADE FDTD slab ({}, {} steps): min |S11| = {:.2} dB, max |R| err = {:.4}, max |T| err = {:.4}",
                fp.dispersion, r.steps_run, min_s11, r.max_r_err, r.max_t_err
            ));
        }
        "Circuit-Coupled Port Co-Sim" => {
            let f_mid = 0.5 * (fp.f_start + fp.f_stop);
            let dx = (C0 / (fp.f_stop * cpl)).clamp(5.0e-4, 5.0e-3);
            let n_steps = fp.n_steps.clamp(120, 1500) as usize;
            let dt_est = 0.95 * dx / (C0 * 3.0_f64.sqrt());
            let bw = (0.5 * (fp.f_stop - fp.f_start)).max(0.25 * f_mid);
            let tau_s = (1.0 / (PI * bw)).min(0.12 * n_steps as f64 * dt_est);
            let t0_s = 3.5 * tau_s;
            let cpml6 = FdtdBoundary::Cpml { cells: 6, m: 3.0, kappa_max: 7.0, alpha_max: 0.05 };
            let cfg = FdtdCircuitCoSimConfig {
                nx: 20,
                ny: 20,
                nz: 20,
                dx,
                dy: dx,
                dz: dx,
                cfl: 0.95,
                n_steps,
                boundaries: FdtdBoundaries {
                    x_min: cpml6,
                    x_max: cpml6,
                    y_min: cpml6,
                    y_max: cpml6,
                    z_min: cpml6,
                    z_max: cpml6,
                },
                port_axis: FdtdAxis::Z,
                port_i: 10,
                port_j: 10,
                port_k: 10,
                port_n_series: 1,
                circuit: RlcCircuitPortSpec {
                    port_id: 1,
                    r_source_ohm: z0_ohm,
                    l_series_h: None,
                    r_parallel_ohm: None,
                    c_parallel_f: None,
                    l_parallel_h: None,
                    waveform: Waveform::ModulatedGaussian { f_center_hz: f_mid, t0_s, tau_s, amp: v_amp },
                },
                dielectric_box: None,
                compare_with_lumped_port: true,
            };
            let r = solve_rf_circuit_transient_fdtd(&cfg)?;
            push_curve(res, comp, "port voltage (V)", "time", "s", "V", r.times_s.clone(), r.v_port_v.clone());
            push_series(res, comp, "port voltage", "V", &r.times_s, &r.v_port_v);

            push_metric(res, comp, "delivered energy", r.energy_delivered_j, "J");
            push_metric(res, comp, "energy balance error", r.energy_balance_rel_err, "-");

            log(format!(
                "{comp}: 3D FDTD circuit-coupled port co-sim ({} steps, R_s = {z0_ohm:.1} Ohm): E_deliv = {:.3e} J, bal err = {:.2e}",
                cfg.n_steps, r.energy_delivered_j, r.energy_balance_rel_err
            ));
        }
        _ => {
            // Waveguide Wideband S-Params (default)
            let has_slab = slab_length > 0.0
                && slab_length < 0.85 * length_l
                && ((slab_eps_r - 1.0).abs() > 1e-6 || slab_sigma > 0.0);
            let slab = if has_slab {
                let x0 = 0.5 * (length_l - slab_length);
                let x1 = 0.5 * (length_l + slab_length);
                Some((x0, x1, slab_eps_r, slab_sigma))
            } else {
                None
            };
            let r = run_fdtd_waveguide_wideband(width_a, height_b, length_l, slab, &freqs, cpl);
            let s11_db: Vec<f64> = r.s11.iter().map(|c| mag_to_db(c.norm())).collect();
            let s21_db: Vec<f64> = r.s21.iter().map(|c| mag_to_db(c.norm())).collect();
            let min_s11 = s11_db.iter().copied().fold(f64::INFINITY, f64::min);
            let mid = r.freqs_hz.len() / 2;

            let s_mats: Vec<NPortMatrix> = r
                .s11
                .iter()
                .zip(&r.s21)
                .map(|(&s11, &s21)| NPortMatrix {
                    n_ports: 2,
                    data: vec![s11, s21, s21, s11],
                    z0: vec![z0_ohm, z0_ohm],
                })
                .collect();
            push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), s11_db.clone());
            push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), s21_db.clone());
            push_s_matrix_spectra(res, comp, &r.freqs_hz, &s_mats, z0_ohm);
            push_curve(res, comp, "port voltage (V)", "time", "s", "V", r.time_s.clone(), r.v1_time.clone());
            push_series(res, comp, "port voltage", "V", &r.time_s, &r.v1_time);

            push_metric(res, comp, "min |S11|", min_s11, "dB");
            push_metric(res, comp, "mid-band |S21|", s21_db[mid], "dB");
            push_metric(res, comp, "TE10 cutoff frequency", r.cutoff_hz, "Hz");

            log(format!(
                "{comp}: 3D FDTD wideband waveguide ({} steps): f_c = {:.3} GHz, min |S11| = {:.2} dB, mid |S21| = {:.2} dB",
                r.steps_run,
                r.cutoff_hz * 1e-9,
                min_s11,
                s21_db[mid]
            ));
        }
    }

    progress(1.0);
    Ok(())
}

// =================================================================================================
// 3. `rf_em_2d` executor
// =================================================================================================

fn run_rf_em_2d(
    p: &P<'_>,
    res: &mut CaseResult,
    _cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let ep = RfEm2dParams::try_read(p)?;

    let mut length_x = ep.length_x;
    let mut period_y = ep.period_y;
    let mut eps_r = ep.eps_r;
    let is_tm = ep.polarization.starts_with("TM");

    // Model-map imports from `part`
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell", "body"]);
    if let Some(part) = parts.first().copied() {
        if let Some([lx, ly, _]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "length_x") && lx > 1e-4 {
                length_x = lx;
            }
            if !analysis_map::is_param_driven(p.comp, "period_y") && ly > 1e-4 {
                period_y = ly;
            }
        }
        if !analysis_map::is_param_driven(p.comp, "eps_r")
            && let Some(er) = analysis_map::eval_part_material(p.project, p.case, part, "eps_r")
            && er > 0.0
        {
            eps_r = er;
        }
    }

    let mat = RfMaterial::dielectric("Dielectric2D", eps_r, ep.tan_delta, 2000.0, 900.0, 1.0);

    match ep.solver.as_str() {
        "Scattered-Field RCS (FEM)" => {
            let lx = length_x.max(4.5 * ep.radius_outer);
            let ly = lx;
            let nx_p = ep.nx.clamp(16, 60) as usize;
            let ny_p = nx_p;
            let scatterer = if ep.structure == "Dielectric Slab" {
                Scatterer2d::Rect {
                    x_min: -0.5 * ep.slab_thick.min(0.45 * lx),
                    x_max: 0.5 * ep.slab_thick.min(0.45 * lx),
                    y_min: -0.5 * period_y.min(0.45 * ly),
                    y_max: 0.5 * period_y.min(0.45 * ly),
                    kind: ScattererMaterial::Volume(mat),
                }
            } else {
                Scatterer2d::Circle {
                    cx: 0.0,
                    cy: 0.0,
                    radius: ep.radius_outer.min(0.28 * lx),
                    kind: ScattererMaterial::Pec,
                }
            };
            let cfg = Scattered2dConfig {
                lx,
                ly,
                nx_phys: nx_p,
                ny_phys: ny_p,
                pml_cells: 8,
                pml_order: 3,
                pml_kappa: 1.0,
                phi_inc_deg: ep.theta_inc_deg,
                is_tm,
                n_far_angles: 72,
                nff_inset_cells: 3,
                temp_k: 293.15,
                scatterers: vec![scatterer],
            };
            let r = solve_scattered_2d(&cfg, ep.freq_hz)?;
            let phi_deg: Vec<f64> = r.phi_rad.iter().map(|a| a.to_degrees()).collect();
            push_curve(res, comp, "bistatic echo width (m)", "angle φ", "deg", "m", phi_deg, r.sigma_2d_m.clone());

            push_metric(res, comp, "monostatic echo width", r.monostatic_sigma_2d_m, "m");
            if ep.structure != "Dielectric Slab" {
                let rad_eff = ep.radius_outer.min(0.28 * lx);
                let exact = pec_cylinder_echo_width(ep.freq_hz, rad_eff, PI, is_tm);
                push_metric(res, comp, "analytic echo width", exact, "m");
            }
            push_scalar_channel(res, comp, "monostatic echo width", "m", r.monostatic_sigma_2d_m);

            let vals: Vec<f32> = r.u_total.iter().map(|c| c.norm() as f32).collect();
            let (fname, funit) = if is_tm { ("|H_z|", "A/m") } else { ("|E_z|", "V/m") };
            push_structured_nodal_field(
                res,
                comp,
                fname,
                funit,
                "f",
                ep.freq_hz,
                format!("{:.3} GHz", ep.freq_hz * 1e-9),
                &r.x_coords,
                &r.y_coords,
                &vals,
            );

            log(format!(
                "{comp}: 2D scattered-field FEM ({}, {}): monostatic sigma_2D = {:.4e} m",
                ep.structure, ep.polarization, r.monostatic_sigma_2d_m
            ));
        }
        "Boundary Mode Analysis (2.5D)" => {
            let mesh = if ep.structure == "Coaxial Cross-Section" {
                let nr = ep.ny.clamp(3, 10) as usize;
                let nt = ep.nx.clamp(16, 40) as usize;
                SimplexMesh::annulus(0.0, 0.0, ep.radius_inner, ep.radius_outer, nr, nt)?
            } else {
                let nx_m = ep.nx.clamp(4, 20) as usize;
                let ny_m = ep.ny.clamp(4, 16) as usize;
                SimplexMesh::rectangle(0.0, 0.0, length_x, period_y, nx_m, ny_m)?
            };
            let cfg = BoundaryModeConfig {
                num_modes: ep.n_modes.clamp(1, 8) as usize,
                region_materials: vec![mat],
                wall_bcs: Vec::new(),
                temp_k: 293.15,
                n_eff_guess: None,
                max_iter: 40,
                tol: 1.0e-8,
            };
            let modes = solve_boundary_modes_2d(&mesh, ep.freq_hz, &cfg)?;
            let m0 = modes.first().ok_or_else(|| format!("{comp}: boundary mode solver returned no modes"))?;

            push_metric(res, comp, "dominant n_eff", m0.n_eff.re, "-");
            push_metric(res, comp, "dominant cutoff frequency", m0.cutoff_hz, "Hz");
            push_scalar_channel(res, comp, "dominant n_eff", "-", m0.n_eff.re);
            push_scalar_channel(res, comp, "dominant cutoff frequency", "Hz", m0.cutoff_hz);

            if modes.len() >= 2 {
                let idx: Vec<f64> = (1..=modes.len()).map(|i| i as f64).collect();
                let neffs: Vec<f64> = modes.iter().map(|m| m.n_eff.re).collect();
                let fcs: Vec<f64> = modes.iter().map(|m| m.cutoff_hz).collect();
                push_curve(res, comp, "mode n_eff", "mode", "-", "-", idx.clone(), neffs);
                push_curve(res, comp, "mode cutoff frequency (Hz)", "mode", "-", "Hz", idx, fcs);
            }

            // Project cell-centroid |E_t| to nodes for 2D visualization
            let nv = mesh.nodes.len();
            let mut sum_v = vec![0.0_f64; nv];
            let mut cnt_v = vec![0usize; nv];
            let mut tris = Vec::with_capacity(mesh.n_cells());
            for ci in 0..mesh.n_cells() {
                let c = mesh.cells[ci];
                tris.push([c[0], c[1], c[2]]);
                let emag = (m0.e_xy_cells[ci][0].norm_sqr() + m0.e_xy_cells[ci][1].norm_sqr()).sqrt();
                for k in 0..3 {
                    let vi = c[k] as usize;
                    sum_v[vi] += emag;
                    cnt_v[vi] += 1;
                }
            }
            let vals: Vec<f32> = sum_v
                .iter()
                .zip(&cnt_v)
                .map(|(&s, &n)| if n > 0 { (s / n as f64) as f32 } else { 0.0 })
                .collect();
            let nodes: Vec<[f32; 2]> = mesh.nodes.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
            let outline = mesh
                .outline_segments()
                .into_iter()
                .map(|[a, b]| [[a[0] as f32, a[1] as f32], [b[0] as f32, b[1] as f32]])
                .collect();
            res.pde_fields.push(PdeFieldViz {
                comp: comp.into(),
                field: "|E_t| (dominant mode)".into(),
                unit: "V/m".into(),
                axis: "mode".into(),
                nodes,
                tris,
                outline,
                frames: vec![PdeFrame { t: 1.0, label: format!("{:?} n_eff={:.3}", m0.kind, m0.n_eff.re), values: vals }],
            });

            log(format!(
                "{comp}: 2.5D boundary modes ({}, {} modes): dominant {:?} n_eff = {:.4}, f_c = {:.3} GHz",
                ep.structure,
                modes.len(),
                m0.kind,
                m0.n_eff.re,
                m0.cutoff_hz * 1e-9
            ));
        }
        "Time-Explicit DG-TD (LSERK4)" => {
            let order = ep.dg_order.clamp(1, 2) as usize;
            let nx_dg = ep.nx.clamp(4, 14) as usize;
            let ny_dg = ep.ny.clamp(4, 12) as usize;
            let r = if ep.structure == "Dielectric Slab" {
                run_dgtd_dielectric_pulse(length_x, period_y, eps_r.max(1.0), nx_dg, ny_dg, order)?
            } else {
                run_dgtd_cavity_mode(length_x, period_y, nx_dg, ny_dg, order, 4)?
            };
            let probe0 = r.probe_f0.first().cloned().unwrap_or_default();
            push_curve(res, comp, "DG probe E_z (V/m)", "time", "s", "V/m", r.times_s.clone(), probe0.clone());
            push_curve(res, comp, "DG energy (J)", "time", "s", "J/m", r.times_s.clone(), r.energy_j_m.clone());
            push_series(res, comp, "DG probe E_z", "V/m", &r.times_s, &probe0);
            push_series(res, comp, "DG energy", "J/m", &r.times_s, &r.energy_j_m);

            let f_peak = r.peak_freq_hz.unwrap_or(0.0);
            push_metric(res, comp, "DG peak frequency", f_peak, "Hz");
            push_metric(res, comp, "DG energy drift", r.energy_drift_rel, "-");
            if let Some(f_ref) = r.reference_freq_hz {
                push_metric(res, comp, "analytic resonant frequency", f_ref, "Hz");
            }

            log(format!(
                "{comp}: 2D LSERK4 DG-TD (p={order}, {} cells, {} steps): f_peak = {:.4} GHz, energy drift = {:.3e}",
                r.n_cells,
                r.n_steps,
                f_peak * 1e-9,
                r.energy_drift_rel
            ));
        }
        _ => {
            // Floquet Periodic FEM (default)
            let nx_p = ep.nx.clamp(12, 100) as usize;
            let ny_p = ep.ny.clamp(4, 48) as usize;
            let mut inclusions = Vec::new();
            let mut tbc_sheets = Vec::new();
            let mut backing = None;

            match ep.structure.as_str() {
                "Salisbury / Resistive Sheet (TBC)" => {
                    let spacer = ep.slab_thick.min(0.65 * length_x).max(0.1 * length_x);
                    let x_sheet = (length_x - spacer).max(0.25 * length_x);
                    tbc_sheets.push(TbcSheetSpec {
                        x_pos: x_sheet,
                        kind: TbcSheetKind::resistive(ep.sheet_rs_ohm),
                    });
                    backing = Some(FloquetBacking::Pec);
                }
                "PEC Cylinder" => {
                    inclusions.push(FloquetInclusion::Circle {
                        cx: 0.5 * length_x,
                        cy: 0.5 * period_y,
                        radius: ep.radius_inner.min(0.42 * period_y).min(0.35 * length_x),
                        material: RfMaterial::copper(),
                    });
                }
                _ => {
                    let thick = ep.slab_thick.min(0.6 * length_x);
                    let x0 = 0.5 * (length_x - thick);
                    let x1 = 0.5 * (length_x + thick);
                    inclusions.push(FloquetInclusion::Rect {
                        x_min: x0,
                        x_max: x1,
                        y_min: 0.0,
                        y_max: period_y,
                        material: mat,
                    });
                }
            }

            // Scale PML cell count so physical depth d_pml >= 0.35 * lambda_0 / cos(theta).max(0.25)
            // stays constant or grows under mesh refinement instead of shrinking with dx.
            let lambda_0 = C0 / ep.freq_hz.max(1.0);
            let cos_inc = ep.theta_inc_deg.to_radians().cos().abs().max(0.25);
            let dx_p = length_x / nx_p as f64;
            let pml_cells = ((0.35 * lambda_0 / (cos_inc * dx_p)).ceil() as usize).clamp(8, 64);

            let cfg = FloquetConfig {
                length_x,
                period_y,
                nx_phys: nx_p,
                ny: ny_p,
                pml_cells,
                pml_order: 3,
                pml_kappa: 1.0,
                theta_inc_deg: ep.theta_inc_deg,
                is_tm,
                temp_k: 293.15,
                max_order: 2,
                inclusions,
                tbc_sheets,
                backing,
            };
            let r = solve_floquet_2d(&cfg, ep.freq_hz)?;
            let r0 = r.r_0.norm();
            let t0 = r.t_0.norm();

            push_metric(res, comp, "|R0|", r0, "-");
            push_metric(res, comp, "|T0|", t0, "-");
            push_metric(res, comp, "absorption", r.absorption, "-");
            push_metric(res, comp, "power balance error", r.power_balance_err, "-");

            push_scalar_channel(res, comp, "|R0|", "-", r0);
            push_scalar_channel(res, comp, "|T0|", "-", t0);
            push_scalar_channel(res, comp, "absorption", "-", r.absorption);

            let vals: Vec<f32> = r.field.iter().map(|c| c.norm() as f32).collect();
            let (fname, funit) = if is_tm { ("|H_z|", "A/m") } else { ("|E_z|", "V/m") };
            push_structured_nodal_field(
                res,
                comp,
                fname,
                funit,
                "f",
                ep.freq_hz,
                format!("{:.3} GHz", ep.freq_hz * 1e-9),
                &r.x_coords,
                &r.y_coords,
                &vals,
            );

            log(format!(
                "{comp}: 2D Floquet FEM ({}, {}, theta={:.1} deg): |R0| = {:.4}, |T0| = {:.4}, A = {:.4}, bal err = {:.2e}",
                ep.structure, ep.polarization, ep.theta_inc_deg, r0, t0, r.absorption, r.power_balance_err
            ));
        }
    }

    progress(1.0);
    Ok(())
}

// =================================================================================================
// 4. `rf_antenna` executor
// =================================================================================================

fn run_rf_antenna(
    p: &P<'_>,
    res: &mut CaseResult,
    _cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let ap = RfAntennaParams::try_read(p)?;

    let mut length_m = ap.length_m;
    let mut plate_w = ap.plate_w;
    let mut plate_h = ap.plate_h;
    let mut radius_m = ap.radius_m;
    let mut z0_ohm = ap.z0_ohm;

    // Model-map imports from `part`
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell", "body"]);
    if let Some(part) = parts.first().copied() {
        if let Some([lx, ly, lz]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "plate_w") && lx > 1e-4 {
                plate_w = lx;
            }
            if !analysis_map::is_param_driven(p.comp, "plate_h") && ly > 1e-4 {
                plate_h = ly;
            }
            if !analysis_map::is_param_driven(p.comp, "length_m") && lz > 1e-4 {
                length_m = lz;
            }
        }
        if let Some((r_c, l_c)) = analysis_map::part_cylinder_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "radius_m") && r_c > 1e-4 {
                radius_m = r_c;
            }
            if !analysis_map::is_param_driven(p.comp, "length_m") && l_c > 1e-4 {
                length_m = l_c;
            }
        }
    }

    // Model-map imports from `port` (`el_resistor`, `el_capacitor`, `el_inductor`)
    let port_comps = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["port"],
        &["el_resistor", "el_capacitor", "el_inductor"],
    );
    let mut wired_stages: Vec<MatchingStage> = Vec::new();
    for pc in &port_comps {
        match pc.kind.as_str() {
            "el_resistor" => {
                if !analysis_map::is_param_driven(p.comp, "z0_ohm")
                    && let Some(r) = analysis_map::eval_fn0(p.project, p.case, pc, "r")
                    && r > 0.0
                {
                    z0_ohm = r;
                }
            }
            "el_inductor" => {
                if let Some(l) = analysis_map::eval_fn0(p.project, p.case, pc, "l")
                    && l > 0.0
                {
                    wired_stages.push(MatchingStage::Series(RlcBranch::series_l(l)));
                }
            }
            "el_capacitor" => {
                if let Some(c) = analysis_map::eval_fn0(p.project, p.case, pc, "c")
                    && c > 0.0
                {
                    wired_stages.push(MatchingStage::Shunt(RlcBranch::shunt_c(c)));
                }
            }
            _ => {}
        }
    }

    match ap.method.as_str() {
        "3D Physical Optics RCS" => {
            let facets = match ap.target.as_str() {
                "PEC Sphere" => po_sphere(radius_m, 16, 32),
                "PEC Cylinder" => po_cylinder(radius_m, length_m.max(2.0 * radius_m), 24, 6),
                _ => po_flat_plate(plate_w, plate_h, 6, 6),
            };
            // Normal incidence along -z, E along +x; theta = 0 (+z) is monostatic backscatter.
            let n_ang = 73usize;
            let mut theta_deg = Vec::with_capacity(n_ang);
            let mut obs_dirs = Vec::with_capacity(n_ang);
            for i in 0..n_ang {
                let deg = 180.0 * (i as f64) / ((n_ang - 1) as f64);
                let th = deg.to_radians();
                theta_deg.push(deg);
                obs_dirs.push([th.sin(), 0.0, th.cos()]);
            }
            let r = solve_po_scattering(&facets, ap.freq_hz, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], &obs_dirs);
            let mono = r.rcs_m2[0];
            let mono_dbsm = r.rcs_dbsm[0];

            push_curve(res, comp, "bistatic RCS (dBsm)", "angle θ", "deg", "dBsm", theta_deg, r.rcs_dbsm.clone());
            push_metric(res, comp, "monostatic RCS", mono, "m^2");
            push_metric(res, comp, "monostatic RCS (dBsm)", mono_dbsm, "dBsm");
            push_scalar_channel(res, comp, "monostatic RCS", "dBsm", mono_dbsm);

            log(format!(
                "{comp}: 3D Physical Optics RCS ({}, {} lit facets): monostatic sigma = {mono:.4e} m^2 ({mono_dbsm:.2} dBsm)",
                ap.target, r.lit_facets
            ));
        }
        "2D Open-Region BEM (CFIE)" => {
            let n_seg = ap.n_segments.clamp(16, 120) as usize;
            let (contour, is_closed) = if ap.target == "PEC Flat Plate" {
                (bem_contour_strip(plate_w, n_seg), false)
            } else {
                (bem_contour_circle(radius_m, n_seg), true)
            };
            let n_ang = 73usize;
            let obs_rad: Vec<f64> = (0..n_ang).map(|i| 2.0 * PI * (i as f64) / ((n_ang - 1) as f64)).collect();
            let obs_deg: Vec<f64> = obs_rad.iter().map(|a| a.to_degrees()).collect();
            let cfg = Bem2dConfig {
                freq_hz: ap.freq_hz,
                inc_angle_rad: 0.0,
                is_tm: true,
                alpha_cfie: 0.5,
                is_closed,
                obs_angles_rad: obs_rad,
            };
            let r = solve_bem_2d_pec_cylinder(&contour, &cfg)?;
            let mono = r.monostatic_echo_width_m;
            let mono_db = 10.0 * mono.max(1.0e-12).log10();

            push_curve(res, comp, "bistatic RCS (dBsm)", "angle φ", "deg", "dB", obs_deg, r.echo_width_db.clone());
            push_metric(res, comp, "monostatic RCS", mono, "m");
            push_metric(res, comp, "monostatic RCS (dBsm)", mono_db, "dB");
            push_scalar_channel(res, comp, "monostatic echo width", "m", mono);

            log(format!(
                "{comp}: 2D CFIE BEM ({}, {n_seg} panels): monostatic echo width = {mono:.4e} m ({mono_db:.2} dB)",
                ap.target
            ));
        }
        "Exact Mie Sphere Reference" => {
            let n_ang = 73usize;
            let mut theta_deg = Vec::with_capacity(n_ang);
            let mut rcs_dbsm = Vec::with_capacity(n_ang);
            for i in 0..n_ang {
                let deg = 180.0 * (i as f64) / ((n_ang - 1) as f64);
                let s = mie_pec_sphere_rcs(radius_m, ap.freq_hz, deg.to_radians(), 0.0);
                theta_deg.push(deg);
                rcs_dbsm.push(s.rcs_dbsm);
            }
            let mono = mie_pec_sphere_monostatic_rcs(radius_m, ap.freq_hz) * (PI * radius_m * radius_m);
            let mono_dbsm = 10.0 * mono.max(1.0e-30).log10();

            push_curve(res, comp, "bistatic RCS (dBsm)", "angle θ", "deg", "dBsm", theta_deg, rcs_dbsm);
            push_metric(res, comp, "monostatic RCS", mono, "m^2");
            push_metric(res, comp, "monostatic RCS (dBsm)", mono_dbsm, "dBsm");
            push_scalar_channel(res, comp, "monostatic RCS", "dBsm", mono_dbsm);

            log(format!(
                "{comp}: Exact Mie PEC sphere (R = {radius_m:.4} m, f = {:.3} GHz): monostatic sigma = {mono:.4e} m^2 ({mono_dbsm:.2} dBsm)",
                ap.freq_hz * 1e-9
            ));
        }
        _ => {
            // 3D Wire MoM (Dipole / Array)
            let n_seg = ap.n_segments.clamp(6, 60) as usize;
            let mut cfg = if ap.target == "Quarter-Wave Monopole" {
                wire_monopole_config(ap.freq_hz, length_m, ap.wire_radius_m, n_seg)
            } else if ap.target == "Linear Phased Array" || ap.n_elements > 1 {
                let n_el = ap.n_elements.clamp(2, 12) as usize;
                let lam = C0 / ap.freq_hz;
                let spacing = ap.spacing_lambda * lam;
                let phase_step = -2.0 * PI * ap.spacing_lambda * ap.steer_deg.to_radians().sin();
                wire_linear_array_config(ap.freq_hz, n_el, spacing, length_m, ap.wire_radius_m, n_seg, phase_step)
            } else {
                wire_dipole_config(ap.freq_hz, length_m, ap.wire_radius_m, n_seg)
            };
            for port in &mut cfg.ports {
                port.z0_ohm = z0_ohm;
            }
            let r = solve_wire_mom(&cfg)?;
            let z_in = r.active_z_in.first().copied().unwrap_or(C64::new(z0_ohm, 0.0));
            let s11_raw = (z_in - z0_ohm) / (z_in + z0_ohm);
            let s11_db = mag_to_db(s11_raw.norm());

            // Harmonic matching network: auto L-section or wired R/L/C stages on `port`
            let mut matched_s11_db = s11_db;
            if ap.auto_match && z_in.re > 0.0 {
                if let Ok(topo) = design_l_section_match(ap.freq_hz, z0_ohm, z_in.re, z_in.im, false) {
                    let spec = CircuitLoadSpec {
                        v_source_peak_v: 1.0,
                        r_source_ohm: z0_ohm,
                        x_source_ohm: 0.0,
                        matching: topo,
                        rf_port2_load_ohm: z0_ohm,
                        z0_ohm,
                    };
                    if let Ok(h) = solve_rf_circuit_harmonic_zin(&[ap.freq_hz], &[z_in], &spec) {
                        matched_s11_db = h.s11_db[0];
                    }
                }
            } else if !wired_stages.is_empty() {
                let spec = CircuitLoadSpec {
                    v_source_peak_v: 1.0,
                    r_source_ohm: z0_ohm,
                    x_source_ohm: 0.0,
                    matching: MatchingTopology::Cascade(wired_stages),
                    rf_port2_load_ohm: z0_ohm,
                    z0_ohm,
                };
                if let Ok(h) = solve_rf_circuit_harmonic_zin(&[ap.freq_hz], &[z_in], &spec) {
                    matched_s11_db = h.s11_db[0];
                }
            }

            // Principal E-plane cut (phi = 0, index 0)
            let n_th = r.pattern.theta_rad.len();
            let mut th_deg = Vec::with_capacity(n_th);
            let mut dir_e_dbi = Vec::with_capacity(n_th);
            for i_th in 0..n_th {
                let smp = r.pattern.sample_at(i_th, 0);
                th_deg.push(smp.theta_rad.to_degrees());
                dir_e_dbi.push(smp.directivity_dbi.max(-40.0));
            }
            // Principal H-plane cut (theta = 90 deg, sweeping phi across azimuth)
            let i_th_eq = r
                .pattern
                .theta_rad
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (**a - 0.5 * PI).abs().total_cmp(&(**b - 0.5 * PI).abs()))
                .map(|(i, _)| i)
                .unwrap_or(n_th / 2);
            let n_ph = r.pattern.phi_rad.len();
            let mut ph_deg = Vec::with_capacity(n_ph + 1);
            let mut dir_h_dbi = Vec::with_capacity(n_ph + 1);
            let mut h_peak_deg = 0.0_f64;
            let mut h_peak_dbi = f64::NEG_INFINITY;
            for i_ph in 0..n_ph {
                let smp = r.pattern.sample_at(i_th_eq, i_ph);
                let deg = smp.phi_rad.to_degrees();
                let d_dbi = smp.directivity_dbi.max(-40.0);
                if d_dbi > h_peak_dbi {
                    h_peak_dbi = d_dbi;
                    h_peak_deg = deg;
                }
                ph_deg.push(deg);
                dir_h_dbi.push(d_dbi);
            }
            if n_ph >= 2 && ph_deg.last().copied().unwrap_or(0.0) < 359.0 {
                ph_deg.push(360.0);
                dir_h_dbi.push(dir_h_dbi[0]);
            }
            if !h_peak_dbi.is_finite() {
                h_peak_dbi = r.pattern.max_directivity_dbi;
            }
            let peak_sample = r
                .pattern
                .samples
                .iter()
                .max_by(|a, b| a.directivity_lin.total_cmp(&b.directivity_lin));
            let ar_db = peak_sample
                .map(|s| if s.polarization.axial_ratio_db.is_finite() { s.polarization.axial_ratio_db.min(60.0) } else { 60.0 })
                .unwrap_or(60.0);

            push_curve(res, comp, "directivity E-plane (dBi)", "angle θ", "deg", "dBi", th_deg, dir_e_dbi);
            push_curve(res, comp, "directivity H-plane (dBi)", "angle φ", "deg", "dBi", ph_deg, dir_h_dbi);

            push_metric(res, comp, "Re(Z_in)", z_in.re, "Ω");
            push_metric(res, comp, "Im(Z_in)", z_in.im, "Ω");
            push_metric(res, comp, "|S11|", s11_db, "dB");
            push_metric(res, comp, "matched |S11|", matched_s11_db, "dB");
            push_metric(res, comp, "peak directivity", r.pattern.max_directivity_dbi, "dBi");
            push_metric(res, comp, "realized gain", r.pattern.realized_gain_dbi, "dBi");
            push_metric(res, comp, "HPBW E-plane", r.pattern.hpbw_e_deg, "deg");
            push_metric(res, comp, "HPBW H-plane", r.pattern.hpbw_h_deg, "deg");
            push_metric(res, comp, "H-plane peak angle", h_peak_deg, "deg");
            push_metric(res, comp, "H-plane peak directivity", h_peak_dbi, "dBi");
            push_metric(res, comp, "axial ratio", ar_db, "dB");

            push_scalar_channel(res, comp, "Re(Z_in)", "Ω", z_in.re);
            push_scalar_channel(res, comp, "|S11|", "dB", s11_db);
            push_scalar_channel(res, comp, "peak directivity", "dBi", r.pattern.max_directivity_dbi);

            log(format!(
                "{comp}: 3D Wire MoM ({}, {} basis): Z_in = {:.2} {:+.2}j Ohm, |S11| = {:.2} dB (matched {:.2} dB), D_max = {:.2} dBi, HPBW_E = {:.1} deg, HPBW_H = {:.1} deg (H-peak {:.2} dBi @ {:.1} deg)",
                ap.target,
                r.n_basis,
                z_in.re,
                z_in.im,
                s11_db,
                matched_s11_db,
                r.pattern.max_directivity_dbi,
                r.pattern.hpbw_e_deg,
                r.pattern.hpbw_h_deg,
                h_peak_dbi,
                h_peak_deg
            ));
        }
    }

    progress(1.0);
    Ok(())
}

// =================================================================================================
// 5. `rf_tline` executor
// =================================================================================================

fn run_rf_tline(
    p: &P<'_>,
    res: &mut CaseResult,
    _cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let tp = RfTlineParams::try_read(p)?;

    let mut v_source_v = tp.v_source_v;
    let mut r_source_ohm = tp.r_source_ohm;
    let mut r_load_ohm = tp.r_load_ohm;
    let mut c_load_f = tp.c_load_f;
    let mut l_load_h = 10.0e-9_f64;
    let mut diode_is = 1.0e-6_f64;
    let mut diode_rs = 5.0_f64;

    // Model-map imports from `port1`
    let p1_comps = analysis_map::connected_by_kinds(p.project, p.comp.id, &["port1"], &["el_vsource", "el_resistor"]);
    for c1 in &p1_comps {
        match c1.kind.as_str() {
            "el_vsource" => {
                if !analysis_map::is_param_driven(p.comp, "v_source_v")
                    && let Some(v) = eval_vsource_amp(p.project, p.case, c1)
                {
                    v_source_v = v;
                }
            }
            "el_resistor" => {
                if !analysis_map::is_param_driven(p.comp, "r_source_ohm")
                    && let Some(r) = analysis_map::eval_fn0(p.project, p.case, c1, "r")
                    && r >= 0.0
                {
                    r_source_ohm = r;
                }
            }
            _ => {}
        }
    }

    // Model-map imports from `port2`
    let p2_comps = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["port2"],
        &["el_resistor", "el_capacitor", "el_inductor", "el_diode"],
    );
    for c2 in &p2_comps {
        match c2.kind.as_str() {
            "el_resistor" => {
                if !analysis_map::is_param_driven(p.comp, "r_load_ohm")
                    && let Some(r) = analysis_map::eval_fn0(p.project, p.case, c2, "r")
                    && r > 0.0
                {
                    r_load_ohm = r;
                }
            }
            "el_capacitor" => {
                if !analysis_map::is_param_driven(p.comp, "c_load_f")
                    && let Some(c) = analysis_map::eval_fn0(p.project, p.case, c2, "c")
                    && c > 0.0
                {
                    c_load_f = c;
                }
            }
            "el_inductor" => {
                if let Some(l) = analysis_map::eval_fn0(p.project, p.case, c2, "l")
                    && l > 0.0
                {
                    l_load_h = l;
                }
            }
            "el_diode" => {
                if let Some(is_v) = analysis_map::eval_explicit_num(p.project, p.case, c2, "is")
                    && is_v > 0.0
                {
                    diode_is = is_v;
                }
                if let Some(rs_v) = analysis_map::eval_explicit_num(p.project, p.case, c2, "rs")
                    && rs_v >= 0.0
                {
                    diode_rs = rs_v;
                }
            }
            _ => {}
        }
    }

    let xsec = match tp.cross_section.as_str() {
        "Coaxial (2D FEM)" => TlineCrossSection::CoaxialFem2d {
            r_inner: tp.r_inner,
            r_outer: tp.r_outer,
            eps_r: tp.eps_r,
            tan_d: tp.tan_delta,
            sigma_cond: tp.sigma_cond,
            n_radial: 12,
            n_theta: 32,
        },
        "Microstrip" => TlineCrossSection::Microstrip {
            w: tp.trace_w,
            h: tp.sub_h,
            t: 35.0e-6,
            eps_r: tp.eps_r,
            tan_d: tp.tan_delta,
            sigma_cond: tp.sigma_cond,
        },
        "Stripline" => TlineCrossSection::Stripline {
            w: tp.trace_w,
            b: 2.0 * tp.sub_h,
            t: 35.0e-6,
            eps_r: tp.eps_r,
            tan_d: tp.tan_delta,
            sigma_cond: tp.sigma_cond,
        },
        "Coplanar Waveguide" => TlineCrossSection::CoplanarWaveguide {
            w: tp.trace_w,
            gap: (0.25 * tp.trace_w).max(1.0e-4),
            h: tp.sub_h,
            eps_r: tp.eps_r,
            tan_d: tp.tan_delta,
            sigma_cond: tp.sigma_cond,
        },
        "Twin-Lead" => TlineCrossSection::TwinLead {
            wire_r: tp.r_inner,
            spacing: tp.r_outer.max(2.5 * tp.r_inner),
            eps_r: tp.eps_r,
            tan_d: tp.tan_delta,
            sigma_cond: tp.sigma_cond,
        },
        _ => TlineCrossSection::Coaxial {
            r_inner: tp.r_inner,
            r_outer: tp.r_outer,
            eps_r: tp.eps_r,
            tan_d: tp.tan_delta,
            sigma_cond: tp.sigma_cond,
        },
    };

    let n_freq = tp.n_freq.clamp(2, 401) as usize;
    let freqs = linspace(tp.f_start, tp.f_stop, n_freq);
    let mid_idx = freqs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - tp.freq_hz).abs().total_cmp(&(*b - tp.freq_hz).abs()))
        .map(|(i, _)| i)
        .unwrap_or(n_freq / 2);

    let transient_load = match tp.load_kind.as_str() {
        "Open" => TlineTransientLoad::Open,
        "Short" => TlineTransientLoad::Short,
        "Capacitor" => TlineTransientLoad::Capacitor { c_f: c_load_f.max(1.0e-15) },
        "Inductor" => TlineTransientLoad::Inductor { l_h: l_load_h.max(1.0e-12) },
        "Schottky Diode" => TlineTransientLoad::Diode {
            i_sat_a: diode_is,
            n_ideality: 1.08,
            v_thermal_v: 0.02585,
            r_series_ohm: diode_rs,
        },
        _ => TlineTransientLoad::Resistor { r_ohm: r_load_ohm },
    };

    let export_spice = tp.export_spice;
    let maybe_export_spice = |f_vec: &[f64], y_vec: &[C64], log_fn: &mut dyn FnMut(String)| {
        if export_spice && f_vec.len() >= 4 && y_vec.len() == f_vec.len() {
            let vf_cfg = VectorFitConfig {
                n_poles: 4.min(f_vec.len() / 2).max(2),
                n_iters: 6,
                fit_proportional: true,
                enforce_passivity: true,
            };
            if let Ok(model) = vector_fit_1port(f_vec, y_vec, &vf_cfg) {
                let netlist = export_spice_subckt(&model, &sanitize_spice_name(comp));
                log_fn(format!(
                    "{comp}: Vector-Fit SPICE .subckt (RMS rel err = {:.3e}, passive = {}):\n{netlist}",
                    model.rms_rel_error, model.is_passive
                ));
            }
        }
    };

    match tp.mode.as_str() {
        "1D Frequency-Domain Line (TL)" => {
            let x_params = extract_tline_params(&xsec, tp.freq_hz)?;
            let omega_ref = 2.0 * PI * tp.freq_hz;
            let z_load = match tp.load_kind.as_str() {
                "Open" => C64::new(1.0e9, 0.0),
                "Short" => C64::new(1.0e-6, 0.0),
                "Capacitor" => C64::new(0.0, -1.0 / (omega_ref * c_load_f.max(1.0e-15))),
                "Inductor" => C64::new(0.0, omega_ref * l_load_h.max(1.0e-12)),
                _ => C64::new(r_load_ohm, 0.0),
            };
            let cfg = TlineFdConfig {
                sections: vec![TlineSection {
                    length_m: tp.length_m,
                    model: TlineSectionModel::CrossSection(xsec),
                }],
                v_source: C64::new(v_source_v, 0.0),
                z_source: C64::new(r_source_ohm, 0.0),
                z_load,
                z0_ref_ohm: tp.z0_ohm,
                n_spatial_per_section: 32,
            };
            let r = solve_tline_fd(&cfg, &freqs)?;
            let s11_db: Vec<f64> = r.s_params.iter().map(|s| mag_to_db(s.get(0, 0).norm())).collect();
            let s21_db: Vec<f64> = r.s_params.iter().map(|s| mag_to_db(s.get(1, 0).norm())).collect();
            let y_in: Vec<C64> = r
                .z_in
                .iter()
                .map(|z| if z.norm() > 1e-12 { C64::new(1.0, 0.0) / *z } else { C64::new(0.0, 0.0) })
                .collect();
            maybe_export_spice(&r.freqs_hz, &y_in, log);

            push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), s11_db.clone());
            push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), s21_db.clone());
            push_s_matrix_spectra(res, comp, &r.freqs_hz, &r.s_params, tp.z0_ohm);

            push_metric(res, comp, "Z0", x_params.z0.re, "Ω");
            push_metric(res, comp, "eps_eff", x_params.eps_eff, "-");
            push_metric(res, comp, "attenuation", x_params.alpha_db_m, "dB/m");
            push_metric(res, comp, "R", x_params.r_ohm_m, "Ω/m");
            push_metric(res, comp, "L", x_params.l_h_m, "H/m");
            push_metric(res, comp, "G", x_params.g_s_m, "S/m");
            push_metric(res, comp, "C", x_params.c_f_m, "F/m");
            push_metric(res, comp, "mid-band |S11|", s11_db[mid_idx], "dB");
            push_metric(res, comp, "mid-band |S21|", s21_db[mid_idx], "dB");
            push_metric(res, comp, "line power loss", r.p_loss_w[mid_idx], "W");

            push_scalar_channel(res, comp, "Z0", "Ω", x_params.z0.re);
            push_scalar_channel(res, comp, "mid-band |S11|", "dB", s11_db[mid_idx]);
            push_scalar_channel(res, comp, "mid-band |S21|", "dB", s21_db[mid_idx]);

            log(format!(
                "{comp}: 1D FD line ({}, l={:.3} m): Z0 = {:.2} Ohm, mid |S11| = {:.2} dB, |S21| = {:.2} dB, P_loss = {:.3e} W",
                tp.cross_section, tp.length_m, x_params.z0.re, s11_db[mid_idx], s21_db[mid_idx], r.p_loss_w[mid_idx]
            ));
        }
        "1D Transient Bergeron (TLT)" => {
            let x_params = extract_tline_params(&xsec, tp.freq_hz)?;
            let delay = (tp.length_m / x_params.v_phase_m_s).max(1.0e-12);
            let mut line = BergeronLine::new(x_params.z0.re.max(1.0), delay, x_params.alpha_np_m * tp.length_m)?;
            let t_end = tp.t_end_s.max(3.0 * delay);
            let dt_s = (0.05 * delay).min(t_end / 200.0).max(t_end / 3000.0).min(0.45 * delay);
            let wf = TlineWaveform::Step {
                amplitude_v: v_source_v,
                t_delay_s: 0.05 * t_end,
                t_rise_s: (0.04 * t_end).min(0.25 * delay),
            };
            let r = run_bergeron_transient(&mut line, &wf, r_source_ohm, &transient_load, t_end, dt_s)?;
            let v_final = r.v_load_v.last().copied().unwrap_or(0.0);

            push_curve(res, comp, "V_in (V)", "time", "s", "V", r.times_s.clone(), r.v_in_v.clone());
            push_curve(res, comp, "V_load (V)", "time", "s", "V", r.times_s.clone(), r.v_load_v.clone());
            push_series(res, comp, "V_in", "V", &r.times_s, &r.v_in_v);
            push_series(res, comp, "V_load", "V", &r.times_s, &r.v_load_v);

            push_metric(res, comp, "Z0", x_params.z0.re, "Ω");
            push_metric(res, comp, "eps_eff", x_params.eps_eff, "-");
            push_metric(res, comp, "attenuation", x_params.alpha_db_m, "dB/m");
            push_metric(res, comp, "DC output voltage", v_final, "V");

            log(format!(
                "{comp}: 1D Bergeron transient ({}, load={}): Z0 = {:.2} Ohm, td = {:.3} ns, V_load_end = {v_final:.3} V",
                tp.cross_section,
                tp.load_kind,
                x_params.z0.re,
                delay * 1e9
            ));
        }
        "1D Transient FDTD (TLT)" => {
            let x_params = extract_tline_params(&xsec, tp.freq_hz)?;
            let delay = (tp.length_m / x_params.v_phase_m_s).max(1.0e-12);
            let t_end = tp.t_end_s.max(3.0 * delay);
            let wf = TlineWaveform::Step {
                amplitude_v: v_source_v,
                t_delay_s: 0.05 * t_end,
                t_rise_s: (0.04 * t_end).min(0.25 * delay),
            };
            let cfg = TlineFdtdConfig::uniform(
                tp.length_m,
                60,
                x_params.r_ohm_m,
                x_params.l_h_m,
                x_params.g_s_m,
                x_params.c_f_m,
                wf,
                r_source_ohm,
                transient_load,
                t_end,
            );
            let r = run_tline_fdtd_transient(&cfg)?;
            let v_final = r.v_load_v.last().copied().unwrap_or(0.0);

            push_curve(res, comp, "V_in (V)", "time", "s", "V", r.times_s.clone(), r.v_in_v.clone());
            push_curve(res, comp, "V_load (V)", "time", "s", "V", r.times_s.clone(), r.v_load_v.clone());
            push_series(res, comp, "V_in", "V", &r.times_s, &r.v_in_v);
            push_series(res, comp, "V_load", "V", &r.times_s, &r.v_load_v);

            push_metric(res, comp, "Z0", x_params.z0.re, "Ω");
            push_metric(res, comp, "eps_eff", x_params.eps_eff, "-");
            push_metric(res, comp, "attenuation", x_params.alpha_db_m, "dB/m");
            push_metric(res, comp, "R", x_params.r_ohm_m, "Ω/m");
            push_metric(res, comp, "L", x_params.l_h_m, "H/m");
            push_metric(res, comp, "G", x_params.g_s_m, "S/m");
            push_metric(res, comp, "C", x_params.c_f_m, "F/m");
            push_metric(res, comp, "DC output voltage", v_final, "V");

            log(format!(
                "{comp}: 1D Telegrapher FDTD ({}, load={}): Z0 = {:.2} Ohm, V_load_end = {v_final:.3} V",
                tp.cross_section, tp.load_kind, x_params.z0.re
            ));
        }
        "Wilkinson 3-Port Divider" => {
            let s_mats = solve_wilkinson_divider(tp.freq_hz, tp.z0_ohm, &freqs, 0.0)?;
            let s11_db: Vec<f64> = s_mats.iter().map(|s| mag_to_db(s.get(0, 0).norm())).collect();
            let s21_db: Vec<f64> = s_mats.iter().map(|s| mag_to_db(s.get(1, 0).norm())).collect();
            let s23_db: Vec<f64> = s_mats.iter().map(|s| mag_to_db(s.get(1, 2).norm())).collect();
            let y11: Vec<C64> = s_mats
                .iter()
                .map(|s| {
                    let g = s.get(0, 0);
                    (C64::new(1.0, 0.0) - g) / (C64::new(tp.z0_ohm, 0.0) * (C64::new(1.0, 0.0) + g))
                })
                .collect();
            maybe_export_spice(&freqs, &y11, log);

            push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", freqs.clone(), s11_db.clone());
            push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", freqs.clone(), s21_db.clone());
            push_curve(res, comp, "|S23| (dB)", "frequency", "Hz", "dB", freqs.clone(), s23_db.clone());
            push_s_matrix_spectra(res, comp, &freqs, &s_mats, tp.z0_ohm);

            push_metric(res, comp, "Z0", tp.z0_ohm, "Ω");
            push_metric(res, comp, "mid-band |S11|", s11_db[mid_idx], "dB");
            push_metric(res, comp, "mid-band |S21|", s21_db[mid_idx], "dB");
            push_metric(res, comp, "isolation |S23|", s23_db[mid_idx], "dB");
            push_scalar_channel(res, comp, "mid-band |S21|", "dB", s21_db[mid_idx]);
            push_scalar_channel(res, comp, "isolation |S23|", "dB", s23_db[mid_idx]);

            log(format!(
                "{comp}: Wilkinson 3-port divider (f0 = {:.3} GHz): |S11| = {:.2} dB, |S21| = {:.2} dB, |S23| = {:.2} dB",
                tp.freq_hz * 1e-9,
                s11_db[mid_idx],
                s21_db[mid_idx],
                s23_db[mid_idx]
            ));
        }
        "Branch-Line 90-deg Coupler" => {
            let s_mats = solve_branch_line_coupler(tp.freq_hz, tp.z0_ohm, &freqs)?;
            let s11_db: Vec<f64> = s_mats.iter().map(|s| mag_to_db(s.get(0, 0).norm())).collect();
            let s21_db: Vec<f64> = s_mats.iter().map(|s| mag_to_db(s.get(1, 0).norm())).collect();
            let s31_db: Vec<f64> = s_mats.iter().map(|s| mag_to_db(s.get(2, 0).norm())).collect();
            let s41_db: Vec<f64> = s_mats.iter().map(|s| mag_to_db(s.get(3, 0).norm())).collect();

            push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", freqs.clone(), s11_db.clone());
            push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", freqs.clone(), s21_db.clone());
            push_curve(res, comp, "|S41| (dB)", "frequency", "Hz", "dB", freqs.clone(), s41_db.clone());
            push_curve(res, comp, "|S31| (dB)", "frequency", "Hz", "dB", freqs.clone(), s31_db.clone());
            push_s_matrix_spectra(res, comp, &freqs, &s_mats, tp.z0_ohm);

            push_metric(res, comp, "Z0", tp.z0_ohm, "Ω");
            push_metric(res, comp, "mid-band |S11|", s11_db[mid_idx], "dB");
            push_metric(res, comp, "mid-band |S21|", s21_db[mid_idx], "dB");
            push_metric(res, comp, "isolation |S41|", s41_db[mid_idx], "dB");
            push_scalar_channel(res, comp, "mid-band |S21|", "dB", s21_db[mid_idx]);

            log(format!(
                "{comp}: Branch-line 90-deg coupler (f0 = {:.3} GHz): |S11| = {:.2} dB, |S21| = {:.2} dB, |S31| = {:.2} dB, |S41| = {:.2} dB",
                tp.freq_hz * 1e-9,
                s11_db[mid_idx],
                s21_db[mid_idx],
                s31_db[mid_idx],
                s41_db[mid_idx]
            ));
        }
        "Quarter-Wave Transformer" => {
            let r = solve_quarter_wave_transformer(tp.z0_ohm, r_load_ohm, tp.freq_hz, &freqs)?;
            let s11_db: Vec<f64> = r.s_params.iter().map(|s| mag_to_db(s.get(0, 0).norm())).collect();
            let s21_db: Vec<f64> = r.s_params.iter().map(|s| mag_to_db(s.get(1, 0).norm())).collect();

            push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), s11_db.clone());
            push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", r.freqs_hz.clone(), s21_db.clone());
            push_s_matrix_spectra(res, comp, &r.freqs_hz, &r.s_params, tp.z0_ohm);

            push_metric(res, comp, "Z0", r.z_transformer_ohm, "Ω");
            push_metric(res, comp, "mid-band |S11|", s11_db[mid_idx], "dB");
            push_metric(res, comp, "mid-band |S21|", s21_db[mid_idx], "dB");
            push_scalar_channel(res, comp, "mid-band |S11|", "dB", s11_db[mid_idx]);

            log(format!(
                "{comp}: Quarter-wave transformer (Z_T = {:.2} Ohm, l = {:.4} m): mid |S11| = {:.2} dB, |S21| = {:.2} dB",
                r.z_transformer_ohm, r.length_m, s11_db[mid_idx], s21_db[mid_idx]
            ));
        }
        "Transient Rectifier Co-Sim" => {
            let v_p = C0 / tp.eps_r.sqrt();
            let delay = (tp.length_m / v_p).max(1.0e-12);
            let period = 1.0 / tp.freq_hz;
            let t_end = tp.t_end_s.max(8.0 * period);
            let dt_target = (period / 30.0).min(0.25 * delay);
            let dt_s = dt_target.max(t_end / 3500.0).min(0.45 * delay);
            let spec = RectifierCircuitSpec {
                freq_hz: tp.freq_hz,
                v_source_amp_v: v_source_v,
                r_source_ohm: r_source_ohm.max(1.0),
                ramp_periods: 2.0,
                z0_ohm: tp.z0_ohm,
                line_length_m: tp.length_m,
                line_velocity_m_s: v_p,
                line_atten_np_m: 0.0,
                diode_i_sat_a: diode_is,
                diode_n_vt_v: 0.028,
                diode_r_series_ohm: diode_rs,
                r_load_ohm,
                c_load_f,
                t_end_s: t_end,
                dt_s,
            };
            let r = solve_rf_circuit_transient_tline(&spec)?;
            let p_loss = (r.p_rf_in_avg_w - r.p_load_total_w).max(0.0);

            push_curve(res, comp, "V_in (V)", "time", "s", "V", r.times_s.clone(), r.v_in_v.clone());
            push_curve(res, comp, "V_load (V)", "time", "s", "V", r.times_s.clone(), r.v_dc_out_v.clone());
            push_series(res, comp, "V_in", "V", &r.times_s, &r.v_in_v);
            push_series(res, comp, "V_load", "V", &r.times_s, &r.v_dc_out_v);

            push_metric(res, comp, "DC output voltage", r.v_dc_avg_v, "V");
            push_metric(res, comp, "RF-to-DC efficiency", r.rf_to_dc_efficiency, "-");
            push_metric(res, comp, "line power loss", p_loss, "W");
            push_metric(res, comp, "energy balance error", r.energy_balance_rel_err, "-");

            log(format!(
                "{comp}: Transient RF rectifier co-sim (f = {:.3} GHz): V_dc = {:.3} V (ripple {:.3} Vpp), eta = {:.1}%, bal err = {:.2e}",
                tp.freq_hz * 1e-9,
                r.v_dc_avg_v,
                r.v_dc_ripple_pp_v,
                100.0 * r.rf_to_dc_efficiency,
                r.energy_balance_rel_err
            ));
        }
        _ => {
            // Cross-Section Parameters (TLP) (default)
            let p0 = extract_tline_params(&xsec, tp.freq_hz)?;
            let sweep = extract_tline_params_sweep(&xsec, &freqs)?;
            let z0_vec: Vec<f64> = sweep.iter().map(|s| s.z0.re).collect();
            let att_vec: Vec<f64> = sweep.iter().map(|s| s.alpha_db_m).collect();
            let eps_vec: Vec<f64> = sweep.iter().map(|s| s.eps_eff).collect();
            let y_char: Vec<C64> = sweep
                .iter()
                .map(|s| if s.z0.norm() > 1e-12 { C64::new(1.0, 0.0) / s.z0 } else { C64::new(0.0, 0.0) })
                .collect();
            maybe_export_spice(&freqs, &y_char, log);

            push_curve(res, comp, "Z0 (Ω)", "frequency", "Hz", "Ω", freqs.clone(), z0_vec);
            push_curve(res, comp, "attenuation (dB/m)", "frequency", "Hz", "dB/m", freqs.clone(), att_vec);
            push_curve(res, comp, "eps_eff", "frequency", "Hz", "-", freqs, eps_vec);

            push_metric(res, comp, "Z0", p0.z0.re, "Ω");
            push_metric(res, comp, "eps_eff", p0.eps_eff, "-");
            push_metric(res, comp, "attenuation", p0.alpha_db_m, "dB/m");
            push_metric(res, comp, "R", p0.r_ohm_m, "Ω/m");
            push_metric(res, comp, "L", p0.l_h_m, "H/m");
            push_metric(res, comp, "G", p0.g_s_m, "S/m");
            push_metric(res, comp, "C", p0.c_f_m, "F/m");

            push_scalar_channel(res, comp, "Z0", "Ω", p0.z0.re);
            push_scalar_channel(res, comp, "eps_eff", "-", p0.eps_eff);
            push_scalar_channel(res, comp, "attenuation", "dB/m", p0.alpha_db_m);

            log(format!(
                "{comp}: TLP {} at {:.3} GHz: Z0 = {:.2} Ohm, eps_eff = {:.3}, alpha = {:.3} dB/m, L = {:.3e} H/m, C = {:.3e} F/m",
                tp.cross_section,
                tp.freq_hz * 1e-9,
                p0.z0.re,
                p0.eps_eff,
                p0.alpha_db_m,
                p0.l_h_m,
                p0.c_f_m
            ));
        }
    }

    progress(1.0);
    Ok(())
}

// =================================================================================================
// 6. `rf_microwave_heating` executor
// =================================================================================================

fn run_rf_microwave_heating(
    p: &P<'_>,
    res: &mut CaseResult,
    _cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let mp = RfMicrowaveHeatingParams::try_read(p)?;

    let mut slab_thick = mp.slab_thick_m;
    let mut area_m2 = mp.area_m2;
    let mut eps_r = mp.eps_r;
    let tan_delta = mp.tan_delta;
    let mut rho = mp.rho;
    let mut cp_val = mp.cp;
    let mut k_th = mp.k_th;
    let mut t_amb = mp.t_amb_k;
    let mut h_conv = mp.h_conv;
    let mut emissivity = mp.emissivity;
    let mut pid_enabled = mp.pid_enabled;
    let mut t_setpoint = mp.t_setpoint_k;
    let mut pid_kp = mp.pid_kp;
    let mut pid_ki = mp.pid_ki;
    let mut part_mat_override = false;

    // Model-map imports from `part`
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell", "body"]);
    if let Some(part) = parts.first().copied() {
        if let Some([lx, ly, lz]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "slab_thick_m") && lx > 1e-4 {
                slab_thick = lx;
            }
            if !analysis_map::is_param_driven(p.comp, "area_m2") && ly > 1e-4 && lz > 1e-4 {
                area_m2 = ly * lz;
            }
        }
        if !analysis_map::is_param_driven(p.comp, "eps_r")
            && let Some(er) = analysis_map::eval_part_material(p.project, p.case, part, "eps_r")
            && er > 0.0
        {
            eps_r = er;
            part_mat_override = true;
        }
        if !analysis_map::is_param_driven(p.comp, "rho")
            && let Some(r_v) = analysis_map::eval_part_material(p.project, p.case, part, "rho")
            && r_v > 0.0
        {
            rho = r_v;
        }
        if !analysis_map::is_param_driven(p.comp, "cp")
            && let Some(c_v) = analysis_map::eval_part_material(p.project, p.case, part, "cp")
            && c_v > 0.0
        {
            cp_val = c_v;
        }
        if !analysis_map::is_param_driven(p.comp, "k_th")
            && let Some(k_v) = analysis_map::eval_part_material(p.project, p.case, part, "k")
            && k_v > 0.0
        {
            k_th = k_v;
        }
    }

    // Model-map imports from `heat`
    let heat_comps = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["heat"],
        &["th_convection", "th_temperature", "th_radiation", "convection_bc", "temperature_bc", "radiation_bc"],
    );
    for hc in &heat_comps {
        match hc.kind.as_str() {
            "th_convection" | "convection_bc" => {
                if !analysis_map::is_param_driven(p.comp, "h_conv")
                    && let Some(h) = analysis_map::eval_fn0(p.project, p.case, hc, "h")
                    && h >= 0.0
                {
                    h_conv = h;
                }
                if !analysis_map::is_param_driven(p.comp, "t_amb_k")
                    && let Some(t) = analysis_map::eval_comp_temp(p.project, p.case, hc)
                {
                    t_amb = t;
                }
            }
            "th_temperature" | "temperature_bc" => {
                if !analysis_map::is_param_driven(p.comp, "t_amb_k")
                    && let Some(t) = analysis_map::eval_comp_temp(p.project, p.case, hc)
                {
                    t_amb = t;
                }
            }
            "th_radiation" | "radiation_bc" => {
                if !analysis_map::is_param_driven(p.comp, "emissivity")
                    && let Some(em) = analysis_map::eval_fn0(p.project, p.case, hc, "emissivity")
                    && (0.0..=1.0).contains(&em)
                {
                    emissivity = em;
                }
            }
            _ => {}
        }
    }

    // Model-map imports from `signal` (`ctl_pid`)
    let pid_comps = analysis_map::connected_by_kinds(p.project, p.comp.id, &["signal"], &["ctl_pid"]);
    if let Some(pid) = pid_comps.first().copied() {
        if !analysis_map::is_param_driven(p.comp, "pid_enabled") {
            pid_enabled = true;
        }
        if !analysis_map::is_param_driven(p.comp, "pid_kp")
            && let Some(kp) = analysis_map::eval_explicit_num(p.project, p.case, pid, "kp")
            && kp >= 0.0
        {
            pid_kp = kp;
        }
        if !analysis_map::is_param_driven(p.comp, "pid_ki")
            && let Some(ki) = analysis_map::eval_explicit_num(p.project, p.case, pid, "ki")
            && ki >= 0.0
        {
            pid_ki = ki;
        }
        if !analysis_map::is_param_driven(p.comp, "t_setpoint_k")
            && let Some(sp) = analysis_map::eval_fn0(p.project, p.case, pid, "sp")
            && sp > 0.0
        {
            t_setpoint = sp;
        }
    }

    let material = if mp.material_preset == "Custom" || part_mat_override {
        RfMaterial::dielectric("CustomLoad", eps_r, tan_delta, rho, cp_val, k_th)
    } else if mp.material_preset.starts_with("Biological") {
        RfMaterial::muscle_tissue()
    } else if mp.material_preset.starts_with("Lossy Ceramic") {
        RfMaterial::dielectric("Lossy Ceramic", 9.0, 0.08, 3600.0, 880.0, 2.5)
    } else {
        RfMaterial::distilled_water()
    };

    let backing = match mp.backing.as_str() {
        "Air" => SlabBacking::Air,
        "PEC Reflector" => SlabBacking::Pec,
        _ => SlabBacking::Matched,
    };

    let is_2d = mp.dimension.starts_with("2D");
    let n_steps = mp.n_steps.clamp(2, 400) as usize;
    let dt_s = mp.t_end_s / n_steps as f64;
    let (wg_a, wg_b) = if (2.1e9..=3.3e9).contains(&mp.freq_hz) {
        (0.08636, 0.04318) // WR-340
    } else {
        let a = 0.70 * C0 / mp.freq_hz;
        (a, 0.5 * a)
    };
    let n_x = if is_2d { mp.nx.clamp(8, 28) as usize } else { mp.nx.clamp(6, 120) as usize };

    let cfg = MicrowaveHeatingConfig {
        freq_hz: mp.freq_hz,
        slab_length_m: if is_2d { (slab_thick / 0.40).max(0.08) } else { slab_thick },
        area_m2,
        incident_power_w: mp.p_in_w,
        material,
        backing,
        n_x,
        n_y: 10,
        waveguide_height_m: wg_a,
        waveguide_depth_m: wg_b,
        load_x_start_frac: 0.30,
        load_x_end_frac: 0.70,
        load_y_start_frac: 0.15,
        load_y_end_frac: 0.85,
        t_init_k: mp.t_init_k,
        t_ambient_k: t_amb,
        h_left_w_m2_k: h_conv,
        h_right_w_m2_k: h_conv,
        emissivity_left: emissivity,
        emissivity_right: emissivity,
        t_end_s: mp.t_end_s,
        dt_s,
        pid: PidControlConfig {
            enabled: pid_enabled,
            t_setpoint_k: t_setpoint,
            kp: pid_kp,
            ki: pid_ki,
            kd: 0.0,
            p_min_w: 0.0,
            p_max_w: mp.p_in_w.max(1.0),
        },
        dirichlet_left_k: None,
        dirichlet_right_k: None,
    };

    let r = if is_2d { solve_microwave_heating_2d(&cfg)? } else { solve_microwave_heating_1d(&cfg)? };
    let s11_db: Vec<f64> = r.s11_mag.iter().map(|&m| mag_to_db(m)).collect();

    let t_max_end = r.t_max_k.last().copied().unwrap_or(mp.t_init_k);
    let t_mean_end = r.t_mean_k.last().copied().unwrap_or(mp.t_init_k);
    let p_abs_end = r.p_abs_w.last().copied().unwrap_or(0.0);
    let s11_end = s11_db.last().copied().unwrap_or(-100.0);

    push_series(res, comp, "T_max", "K", &r.times_s, &r.t_max_k);
    push_series(res, comp, "T_mean", "K", &r.times_s, &r.t_mean_k);
    push_series(res, comp, "P_in", "W", &r.times_s, &r.p_in_w);
    push_series(res, comp, "P_abs", "W", &r.times_s, &r.p_abs_w);
    push_series(res, comp, "|S11|", "dB", &r.times_s, &s11_db);

    push_curve(res, comp, "T_max (K)", "time", "s", "K", r.times_s.clone(), r.t_max_k.clone());
    push_curve(res, comp, "T_mean (K)", "time", "s", "K", r.times_s.clone(), r.t_mean_k.clone());
    push_curve(res, comp, "P_in (W)", "time", "s", "W", r.times_s.clone(), r.p_in_w.clone());
    push_curve(res, comp, "P_abs (W)", "time", "s", "W", r.times_s.clone(), r.p_abs_w.clone());
    push_curve(res, comp, "|S11| (dB)", "time", "s", "dB", r.times_s.clone(), s11_db);

    push_metric(res, comp, "final max temperature", t_max_end, "K");
    push_metric(res, comp, "final mean temperature", t_mean_end, "K");
    push_metric(res, comp, "final absorbed power", p_abs_end, "W");
    push_metric(res, comp, "final |S11|", s11_end, "dB");
    push_metric(res, comp, "energy balance error", r.energy_balance_rel_err, "-");

    if !is_2d {
        push_curve(
            res,
            comp,
            "final temperature profile T(x)",
            "position x",
            "m",
            "K",
            r.x_m.clone(),
            r.final_temp_k.clone(),
        );
    } else if r.nx >= 2 && r.ny >= 2 && r.final_temp_k.len() == r.nx * r.ny {
        let dx = cfg.slab_length_m / r.nx as f64;
        let dy = cfg.waveguide_height_m / r.ny as f64;
        let mut nodes = Vec::with_capacity(4 * r.nx * r.ny);
        let mut tris = Vec::with_capacity(2 * r.nx * r.ny);
        let mut t_vals = Vec::with_capacity(4 * r.nx * r.ny);
        let mut q_vals = Vec::with_capacity(4 * r.nx * r.ny);
        for ix in 0..r.nx {
            for iy in 0..r.ny {
                let x0 = (ix as f64 * dx) as f32;
                let x1 = ((ix + 1) as f64 * dx) as f32;
                let y0 = (iy as f64 * dy) as f32;
                let y1 = ((iy + 1) as f64 * dy) as f32;
                let base = nodes.len() as u32;
                nodes.extend([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
                tris.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
                let idx = ix * r.ny + iy;
                t_vals.extend([r.final_temp_k[idx] as f32; 4]);
                q_vals.extend([r.final_q_rf_w_m3[idx] as f32; 4]);
            }
        }
        let lx = cfg.slab_length_m as f32;
        let ly = cfg.waveguide_height_m as f32;
        let outline = vec![[[0.0, 0.0], [lx, 0.0]], [[lx, 0.0], [lx, ly]], [[lx, ly], [0.0, ly]], [[0.0, ly], [0.0, 0.0]]];
        res.pde_fields.push(PdeFieldViz {
            comp: comp.into(),
            field: "temperature T(x, y)".into(),
            unit: "K".into(),
            axis: "t".into(),
            nodes: nodes.clone(),
            tris: tris.clone(),
            outline: outline.clone(),
            frames: vec![PdeFrame { t: mp.t_end_s, label: format!("t = {:.1} s", mp.t_end_s), values: t_vals }],
        });
        res.pde_fields.push(PdeFieldViz {
            comp: comp.into(),
            field: "RF heating Q_rf(x, y)".into(),
            unit: "W/m^3".into(),
            axis: "t".into(),
            nodes,
            tris,
            outline,
            frames: vec![PdeFrame { t: mp.t_end_s, label: format!("t = {:.1} s", mp.t_end_s), values: q_vals }],
        });
    }

    log(format!(
        "{comp}: {} microwave heating ({}, pid={}): T_max = {t_max_end:.2} K, T_mean = {t_mean_end:.2} K, P_abs = {p_abs_end:.1} W, |S11| = {s11_end:.2} dB, bal err = {:.2e}",
        mp.dimension, mp.material_preset, pid_enabled, r.energy_balance_rel_err
    ));

    progress(1.0);
    Ok(())
}

// =================================================================================================
// Top-level runner entrypoints
// =================================================================================================

/// Runs every RF / microwave component in `project`, merging channels, curves, metrics, and 2D
/// fields into `res`.
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_rf(&c.kind)).collect();
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        let p = P { comp, project, case };
        let mut sub = |f: f32| progress((i as f32 + f.clamp(0.0, 1.0)) / n as f32);
        match comp.kind.as_str() {
            RF_CAVITY_3D => run_rf_cavity_3d(&p, res, cancel, &mut sub, log)?,
            RF_FDTD_3D => run_rf_fdtd_3d(&p, res, cancel, &mut sub, log)?,
            RF_EM_2D => run_rf_em_2d(&p, res, cancel, &mut sub, log)?,
            RF_ANTENNA => run_rf_antenna(&p, res, cancel, &mut sub, log)?,
            RF_TLINE => run_rf_tline(&p, res, cancel, &mut sub, log)?,
            RF_MICROWAVE_HEATING => run_rf_microwave_heating(&p, res, cancel, &mut sub, log)?,
            _ => {}
        }
    }
    progress(1.0);
    Ok(())
}

/// Convenience standalone runner constructing an empty `CaseResult` and executing [`run`].
pub fn run_standalone(project: &Project, case: usize) -> Result<CaseResult, String> {
    let mut res = crate::run::empty_result(project, case);
    let cancel = AtomicBool::new(false);
    let mut logs = Vec::new();
    run(project, case, &mut res, &cancel, &mut |_| {}, &mut |s| logs.push(s))?;
    res.log = logs;
    Ok(res)
}

/// `DomainDescriptor::standalone_run` callback matching [`crate::domain_registry::StandaloneRunFn`].
pub fn standalone_run(
    project: &Project,
    case: usize,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(&str),
) -> Result<CaseResult, String> {
    let mut res = crate::run::empty_result(project, case);
    let mut logs = Vec::new();
    run(project, case, &mut res, cancel, progress, &mut |s| {
        log(&s);
        logs.push(s);
    })?;
    res.log = logs;
    Ok(res)
}
