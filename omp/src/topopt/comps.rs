//! Model-map analysis components for the general-purpose Implicit & Multi-Physics Topology
//! Optimization Platform (`omp::topopt`):
//!
//! | Kind | Parametrization & Solver Core | Primary Outputs |
//! |---|---|---|
//! | `topopt_ipm_motor` | Cascaded 4-stage IPM rotor optimization ([`CachedStatorMotorHarness`] + [`run_topopt_study`]) | Magnet mass reduction, WLTC efficiency, overspeed von Mises stress, hot demagnetization margin, Pareto front, 2D rotor field & `TopOptStudyResult` |
//! | `topopt_implicit_housing` | 3D parametric implicit ribbed gearbox housing or graded TPMS panel ([`GearboxHousingTopOpt`], [`GradedTpmsPanelTopOpt`] + [`run_topopt_study`]) | Mass, static compliance, peak von Mises stress, lights-out rebuild & watertightness telemetry, 2D mid-plane preview & `TopOptStudyResult` |
//! | `topopt_fluid_cht` | 2D staggered-MAC Darcy–Brinkman fluid & conjugate heat transfer ([`solve_fluid_cht_topopt`] or [`ImplicitChannelChtPhysics`]) | Pressure drop, peak heated temperature, dissipation reduction ratio, 2D density/temperature/velocity fields & `TopOptStudyResult` |
//! | `topopt_solid_adv` | Unstructured 2D `Tri3` continuum MMA optimization ([`super::mma::MmaSolver`] + [`eval_compliance_and_ks_stress_unstructured`], [`LangelaarAmFilter`], [`eval_compliant_mechanism_unstructured`], [`eval_modal_unstructured`], [`eval_thermal_conduction_unstructured`]) | Initial/final objective, constraint satisfaction, convergence curve, 2D physical density (and physics) field & `TopOptStudyResult` |
//! | `topopt_wave` | 2D complex-Helmholtz UPML RF & acoustic inverse design ([`solve_rf_topopt`], [`solve_acoustic_topopt`]) | Initial/final $|S_{21}|^2$, $|S_{11}|^2$, acoustic TL / attenuation [dB], convergence curve, 2D permittivity/density field & `TopOptStudyResult` |
//!
//! # Governing Equations (SI Units)
//!
//! * **IPM Traction Motor (`topopt_ipm_motor`)** — Pyrhönen et al. (2014); Burress et al. (ORNL/TM-2011/267);
//!   UN GTR No. 15 WLTP Class 3b; Bertotti (1988); Dowell (1966):
//!   Minimizes permanent-magnet mass $m_{\mathrm{PM}}$ [kg] and maximizes WLTC Class 3b drive-cycle
//!   mean motor efficiency $\eta_{\mathrm{WLTC}}$ [%] subject to Stage-0 implicit SDF DFM bridge
//!   thickness $t_{\mathrm{bridge}} \ge t_{\min}$, Stage-1 overspeed cyclic centrifugal stress
//!   $\max\sigma_{\mathrm{vM}}(\omega_{\mathrm{over}}) \le \sigma_{\mathrm{allow}}$, Stage-2 peak
//!   MTPA / high-speed field-weakening torque envelope and hot demagnetization margin at $T_{\mathrm{PM}}$,
//!   and Stage-3 zero unmet WLTC wheel energy.
//!
//! * **3D Implicit Assembly & Graded TPMS (`topopt_implicit_housing`)** — Schoen (1970); Bronson et al.
//!   (2014); Maskery et al. (2018):
//!   Evaluates smooth signed distance fields $\phi(\mathbf{x}) \le 0$ for solid regions with mass
//!   $m = \rho \int_{\phi \le 0} dV$ [kg], 3D conforming `Tet4` static equilibrium
//!   $\mathbf{K}\mathbf{u} = \mathbf{f}$, compliance $c = \mathbf{f}^T\mathbf{u}$ [J], von Mises
//!   stress $\max\sigma_{\mathrm{vM}} \le \sigma_{\mathrm{allow}}$ [MPa], and optional fundamental
//!   eigenfrequency $\mathbf{K}\boldsymbol{\phi}_1 = (2\pi f_1)^2\mathbf{M}\boldsymbol{\phi}_1$
//!   with $f_1 \ge f_{1,\min}$ [Hz].
//!
//! * **Fluid & Conjugate Heat Transfer (`topopt_fluid_cht`)** — Borrvall & Petersson (2003);
//!   Alexandersen et al. (2014); Harlow & Welch (1965):
//!   Solves incompressible Darcy–Brinkman momentum and advection–diffusion energy on a staggered
//!   MAC grid:
//!   $$\rho(\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \mu\nabla^2\mathbf{u} - \alpha(\bar{\rho})\mathbf{u},
//!     \qquad \nabla\cdot\mathbf{u} = 0, \qquad
//!     \rho c_p (\mathbf{u}\cdot\nabla T) = \nabla\cdot\bigl(k(\bar{\rho})\nabla T\bigr) + q'''$$
//!   with Borrvall–Petersson impermeability
//!   $\alpha(\bar{\rho}) = \alpha_{\min} + (\alpha_{\max}-\alpha_{\min})\frac{q_f(1-\bar{\rho})}{q_f + \bar{\rho}}$
//!   and exact coupled discrete adjoint sensitivities.
//!
//! * **Continuum Structural / Thermal TopOpt (`topopt_solid_adv`)** — Svanberg (1987); Bourdin (2001);
//!   Wang, Lazarov & Sigmund (2011); Langelaar (2016, 2017); Pedersen (2000):
//!   Solves multi-constraint MMA problems on 2D unstructured `Tri3` meshes with cone density filtering
//!   and smooth Heaviside / Langelaar $45^\circ$ AM overhang / 3-field robust projections for
//!   $qp$-relaxed KS von Mises stress ($\tilde{\sigma}_e = \bar{\rho}_e^{q_s}\sigma_{\mathrm{vM},0,e}$),
//!   compliant mechanism output displacement $u_{\mathrm{out}} = \mathbf{L}^T\mathbf{u}$,
//!   RAMP/Pedersen modal soft-min eigenfrequency $\lambda_{\mathrm{KS}}$, and steady heat conduction
//!   thermal compliance $\mathbf{q}^T\mathbf{T}$.
//!
//! * **Wave Inverse Design (`topopt_wave`)** — Jin (2014); Gedney (1996); Sigmund & Jensen (2003);
//!   Christiansen & Sigmund (2021):
//!   Solves the 2D complex-Helmholtz UPML finite-element system $\mathbf{A}(\bar{\rho})\mathbf{u} = \mathbf{b}$
//!   with exact Wirtinger adjoint sensitivities $\mathrm{d}J/\mathrm{d}\bar{\rho}_e = 2\,\mathrm{Re}(\boldsymbol{\lambda}^T (\partial\mathbf{A}/\partial\bar{\rho}_e)\mathbf{u})$
//!   to optimize RF waveguide S-parameters ($|S_{21}|^2$, $|S_{11}|^2$) or acoustic transmission loss
//!   $\mathrm{TL} = -10\log_{10}|t|^2$ [dB] and listener-zone sound attenuation [dB].

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use super::driver::{
    CustomMmaStep, DensityMmaConfig, DensityMmaEval, count_inverted_tets, run_custom_mma_loop,
    run_density_mma,
};
use super::eval_assembly::{
    GearboxHousingTopOpt, GradedTpmsPanelTopOpt, run_lights_out_rebuild_benchmark,
};
use super::eval_fluid_cht::{
    FlowBoundaryBc, FluidChtObjective, FluidChtProblem, FluidChtTopOptConfig,
    ImplicitChannelChtPhysics, ThermalBoundaryBc, solve_fluid_cht_topopt,
};
use super::eval_motor::{
    CachedStatorMotorHarness, MotorHarnessOptions, MotorParamMode, MotorTopOptSpec,
};
use super::eval_solid::{
    ConductivityInterpolation, LoadCase, MassInterpolation, PortSpring, SolidFemWorkspace,
    SolidSolverCache, SolidSolverOptions, StiffnessInterpolation, StressAggregation,
    eval_compliance_and_ks_stress_unstructured, eval_compliance_density,
    eval_compliant_mechanism_unstructured, eval_modal_unstructured,
    eval_thermal_conduction_unstructured,
};
use super::eval_wave::{
    AcousticBoundaryConfig, AcousticTopOptProblem, RfPort2Placement, RfTopOptProblem,
    SparseComplexCache, WaveFilterKind, eval_acoustic_objective, eval_rf_objective,
    solve_acoustic_topopt, solve_rf_topopt,
};
use super::map_extract::{
    ExtractedFluidCht, eval_vec3, extract_fluid_cht_from_map, extract_implicit_3d_from_map,
    extract_ipm_motor_from_map, extract_solid_2d_from_map, extract_wave_from_map,
    find_connected_part, find_wired_bcs, has_connected_target,
};
use super::mma::{
    BetaSchedule, BuildDirection, ConeFilter, DensityFilter, HeavisideProjection,
    LangelaarAmFilter, RobustTriplet,
};
use super::orchestrator::{
    TopOptCandidate, TopOptSearchMethod, TopOptStudyConfig, TopOptStudyResult, run_topopt_study,
};
use super::{
    ConstraintMargin, ContourPoly, SurfaceMeshPreview, TopOptAnnotation2D, TopOptMode,
    TopOptPhysics, TopologySnapshot, build_surface_mesh_preview, cad_assembly_to_domain_2d,
    extract_density_contours_2d,
};
use crate::assemble::{P, TriSurf, Visual};
use crate::fe::implicit_mesh::mesh_implicit_multiregion_3d;
use crate::fe::{ElemShape, Mesh, MeshParams};
use crate::geom::export_implicit::{Contour2D, extract_surface_3d, extrude_contours_2d_to_mesh};
use crate::geom::implicit::TpmsKind;
use crate::library::{Cat, CompDef, Dim, Domain, Physics, Side, choice, int, interface, num, text};
use crate::model::{Component, Project, Value};
use crate::opt::samplers::SobolSeq;
use crate::pde::solid::mat::PlaneKind;
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain, Snapshot};
use crate::validate::Issue;
use crate::wbm_link::FieldResult;

pub const TOPOPT_IPM_MOTOR: &str = "topopt_ipm_motor";
pub const TOPOPT_IMPLICIT_HOUSING: &str = "topopt_implicit_housing";
pub const TOPOPT_FLUID_CHT: &str = "topopt_fluid_cht";
pub const TOPOPT_SOLID_ADV: &str = "topopt_solid_adv";
pub const TOPOPT_WAVE: &str = "topopt_wave";

/// All model-map topology optimization study component kinds exposed by `omp::topopt`.
pub const KINDS: &[&str] = &[
    TOPOPT_IPM_MOTOR,
    TOPOPT_IMPLICIT_HOUSING,
    TOPOPT_FLUID_CHT,
    TOPOPT_SOLID_ADV,
    TOPOPT_WAVE,
];

pub const MOTOR_PRESETS: &[&str] = &["EV 150kW Hairpin IPM", "ORNL 2010 Prius IPM"];
pub const MOTOR_PARAM_MODES: &[&str] = &[
    "Implicit MMV (Capsules)",
    "Implicit B-Spline Level-Set",
];
pub const MOTOR_SEARCH_METHODS: &[&str] = &[
    "Auto",
    "Batch cEHVI BO",
    "Surrogate NSGA-II",
    "CMA-ES",
    "Hybrid BO + Polish",
];

pub const ASSEMBLY_KINDS: &[&str] = &[
    "Ribbed Gearbox Housing 3D",
    "Graded TPMS Panel 3D (Gyroid)",
    "Graded TPMS Panel 3D (Schwarz-P)",
    "Graded TPMS Panel 3D (Diamond)",
];
pub const HOUSING_SEARCH_METHODS: &[&str] = &[
    "Auto",
    "Batch cEHVI BO",
    "Surrogate NSGA-II",
    "CMA-ES",
];

pub const FLUID_CHT_PROBLEMS: &[&str] = &[
    "Cold Plate CHT 2D",
    "Multi-Die SiC Inverter Cold Plate CHT",
    "Pipe Bend 90 deg",
    "Diffuser 2D",
    "Implicit Channel CHT (MMV)",
];

pub const SOLID_ADV_PROBLEMS: &[&str] = &[
    "Stress-Constrained Bracket 2D",
    "AM Overhang Bracket (Langelaar)",
    "L-Bracket Stress (qp-KS)",
    "L-Bracket AM Overhang (45 deg)",
    "Compliant Force Inverter 2D",
    "Compliant Gripper (Nominal 1-Field)",
    "Modal Frequency Cantilever 2D",
    "Thermal Heat Spreader 2D",
    "Connected Part (from map)",
];

pub const WAVE_PROBLEMS: &[&str] = &[
    "RF WR-90 Bandpass Filter",
    "RF WR-90 Mode Converter (TE10->TE20)",
    "RF 90-deg Dielectric Bend",
    "Acoustic Reactive Muffler 2D",
    "Acoustic Sound Barrier 2D",
];

pub fn is_topopt_comp(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_topopt_comp(p: &Project) -> bool {
    p.components.iter().any(|c| is_topopt_comp(&c.kind))
}

/// Whether the model holds only `omp::topopt` analysis components (legacy helper; topopt
/// components normally sit alongside their connected physics parts/domains on the model map).
pub fn topopt_comp_only(p: &Project) -> bool {
    has_topopt_comp(p) && p.components.iter().all(|c| is_topopt_comp(&c.kind))
}

/// Physics filter classification for library panels.
pub fn physics(kind: &str) -> Vec<Physics> {
    match kind {
        TOPOPT_IPM_MOTOR => vec![Physics::Magnetic, Physics::Mechanics, Physics::Thermal],
        TOPOPT_IMPLICIT_HOUSING => vec![Physics::Mechanics],
        TOPOPT_FLUID_CHT => vec![Physics::Fluids, Physics::Thermal],
        TOPOPT_SOLID_ADV => vec![Physics::Mechanics, Physics::Thermal],
        TOPOPT_WAVE => vec![Physics::Electric, Physics::Magnetic, Physics::Acoustics],
        _ => vec![Physics::Mechanics],
    }
}

/// Model-reference notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        TOPOPT_IPM_MOTOR => "Cascaded 4-stage multi-physics Interior Permanent Magnet (IPM) rotor topology optimization combining implicit SDF flux barriers, overspeed centrifugal cyclic stress, hot demagnetization, and WLTC Class 3b drive-cycle efficiency.\n\n\
- Model-map wiring: connect 'machine' (Magnetic) to a 2D Magnetic Domain (mag_domain_2d) carrying stack length, windings, and magnets, and optionally connect 'shaft' (Shaft) to a Shaft component providing maximum speed.\n\
- Parametrizations: Mode A parametric Moving Morphable Voids (MMV capsules) or Mode B free-form cubic B-spline level-set pockets with buried V-magnets.\n\
- Feasibility cascade: Stage 0 SDF DFM & bridge checks (< 1 ms) -> Stage 1 overspeed cyclic stress -> Stage 2 peak MTPA / field-weakening torque & hot demagnetization -> Stage 3 adaptive MachineLut & WLTC efficiency.\n\
- Outputs: magnet mass reduction, WLTC efficiency, overspeed von Mises stress, demagnetization margin, convergence & Pareto curves, 2D rotor field visualization, and full TopOptStudyResult archive.",
        TOPOPT_IMPLICIT_HOUSING => "3D lights-out implicit assembly and spatially graded Triply Periodic Minimal Surface (TPMS) topology optimization with zero-CAD-failure SDF rebuilds, 3D DFM/DfAM gating, and conforming Tet4 elasticity/modal solves.\n\n\
- Model-map wiring: connect 'part' (Mech) to an FE Solid Part (fe_solid) with its material properties, optional CAD twin link, and wired fixed_support / force boundary conditions.\n\
- Assemblies: 8-variable cast ribbed aluminum gearbox housing (with optional 3D modal frequency stage and Sobol lights-out rebuild benchmark) or 6-variable spatially graded Gyroid / Schwarz-P / Diamond TPMS sandwich panel.\n\
- Outputs: mass, static compliance, peak von Mises stress, rebuild & watertight surface reliability telemetry, convergence & Pareto curves, 2D mid-plane section field, and TopOptStudyResult archive.",
        TOPOPT_FLUID_CHT => "2D incompressible Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization on a staggered Marker-and-Cell (MAC) finite-volume grid with exact coupled discrete adjoints.\n\n\
- Model-map wiring: connect 'fluid' (Fluid) to a CFD Fluid Domain (cfd_domain) with wired inlet/outlet/body components, and optionally connect 'heat' (Heat) to a thermal network (th_heat_source) supplying power dissipation.\n\
- Benchmarks: 2D power-module cold plate CHT (Pareto pressure drop vs. KS peak temperature), Borrvall–Petersson 90-degree pipe bend, 2D diffuser, and Mode A implicit dual-branch capsule cold plate.\n\
- Outputs: pressure drop, peak heated temperature, dissipation reduction ratio, convergence / Pareto curves, 2D physical density, velocity magnitude, and temperature fields, plus TopOptStudyResult snapshot.",
        TOPOPT_SOLID_ADV => "2D continuum multi-constraint structural and thermal topology optimization on unstructured Tri3 meshes driven by generalized MMA with exact discrete adjoints.\n\n\
- Model-map wiring: connect 'part' (Mech) to an FE Solid Part (fe_solid) or FE Shell Part (fe_shell) carrying geometry, material properties (E, nu, rho, k), and wired supports, forces, springs (tsda), or thermal boundary conditions.\n\
- Benchmarks & map mode: qp-relaxed KS stress-constrained bracket/L-bracket, Langelaar 45-degree AM overhang-filtered bracket/L-bracket, 3-field robust / nominal compliant gripper, RAMP/Pedersen modal frequency cantilever, conductive heat spreader, and direct Connected Part (from map) mode.\n\
- Outputs: initial/final objective, constraint satisfaction margins, convergence history, 2D physical density (and stress/temperature) field, and TopOptStudyResult snapshot.",
        TOPOPT_WAVE => "2D frequency-domain electromagnetic (RF/photonics) and acoustic wave inverse design using complex Helmholtz FEM with UPML absorbing layers, exact Wirtinger adjoints, density filtering, and Heaviside continuation.\n\n\
- Model-map wiring: connect 'waveguide' (Magnetic) to an RF Waveguide 2D (rf_waveguide_2d) for RF/photonics problems, and/or connect 'acoustic' (Acoustic) to an Acoustic Fluid Domain (ac_domain) with wired sources and microphones for acoustic problems.\n\
- Benchmarks: X-band WR-90 bandpass filter, WR-90 TE10->TE20 mode converter, 90-degree dielectric photonic bend, reactive open-corridor acoustic duct muffler, and half-space outdoor sound barrier.\n\
- Outputs: initial/final |S21|^2 and |S11|^2 or Transmission Loss / attenuation [dB], convergence history, 2D permittivity/density field, and TopOptStudyResult snapshot.",
        _ => "",
    }
}

/// Library definitions for all five `omp::topopt` model-map analysis components.
pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: TOPOPT_IPM_MOTOR,
            name: "IPM Motor Rotor TopOpt (WLTC / Stress / Demag)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "IPM",
            chrono: "TopOpt Motor: 4-stage cascaded IPM rotor optimization (DFM / Stress / Demag / WLTC)",
            description: "Multi-objective IPM traction motor rotor topology optimization minimizing magnet mass and maximizing WLTC Class 3b efficiency subject to DFM bridge rules, overspeed centrifugal cyclic stress, peak/high-speed torque envelope, and hot demagnetization limits. Wire 'machine' to a 2D Magnetic Domain (mag_domain_2d) and optionally 'shaft' to a Shaft component.",
            interfaces: vec![
                interface("machine", Domain::Magnetic, false, Side::Left),
                interface("shaft", Domain::Shaft, false, Side::Bottom),
            ],
            params: vec![
                choice("preset", "Motor preset", "Machine", MOTOR_PRESETS, MOTOR_PRESETS[0]),
                choice("param_mode", "Barrier parametrization", "Machine", MOTOR_PARAM_MODES, MOTOR_PARAM_MODES[0]),
                choice("search_method", "Search algorithm", "Optimizer", MOTOR_SEARCH_METHODS, MOTOR_SEARCH_METHODS[0]),
                int("max_evals", "Maximum evaluations", "Optimizer", 24),
                int("init_doe", "Initial Sobol DOE samples", "Optimizer", 10),
                num("overspeed_factor", "Overspeed multiplier", "Constraints", "-", 1.10)
                    .help("Structural centrifugal stress is evaluated at overspeed_factor * speed_max_rpm."),
                num("pm_temp_c", "Magnet hot temperature", "Constraints", "degC", 150.0),
                num("min_bridge_mm", "Minimum radial bridge", "Constraints", "mm", 1.0),
                num("sigma_allow_mpa", "Allowable overspeed stress", "Constraints", "MPa", 320.0),
                int("run_uq", "Run manufacturing tolerance UQ (0/1)", "Uncertainty Quantification", 0),
            ],
        },
        CompDef {
            kind: TOPOPT_IMPLICIT_HOUSING,
            name: "Implicit 3D Assembly TopOpt (Gearbox / TPMS)",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[],
            icon: "IMP",
            chrono: "TopOpt 3D: Implicit SDF gearbox housing / graded TPMS assembly optimization",
            description: "3D lights-out implicit assembly and spatially graded TPMS lattice topology optimization with 3D DFM/DfAM gating, conforming Tet4 elasticity and optional modal frequency constraints, and optional Sobol rebuild reliability benchmarking. Wire 'part' to an FE Solid Part (fe_solid) with material properties and wired supports/loads.",
            interfaces: vec![interface("part", Domain::Mech, false, Side::Left)],
            params: vec![
                choice("assembly_kind", "3D implicit assembly", "Assembly", ASSEMBLY_KINDS, ASSEMBLY_KINDS[0]),
                choice("search_method", "Search algorithm", "Optimizer", HOUSING_SEARCH_METHODS, HOUSING_SEARCH_METHODS[0]),
                int("max_evals", "Maximum evaluations", "Optimizer", 16),
                int("init_doe", "Initial Sobol DOE samples", "Optimizer", 8),
                num("sigma_allow_mpa", "Allowable von Mises stress", "Constraints", "MPa", 180.0),
                int("enable_modal", "Enable 3D modal frequency stage (0/1)", "Constraints", 0),
                num("f1_min_hz", "Minimum fundamental frequency f1", "Constraints", "Hz", 350.0),
                num("mesh_size_mm", "Target 3D Tet4 mesh size", "Mesh & Benchmark", "mm", 14.0)
                    .help("Gearbox effective range 9-16 mm; TPMS panels scale by 0.28x into 2.8-4.2 mm."),
                int("rebuild_bench_samples", "Lights-out rebuild benchmark samples (0: off)", "Mesh & Benchmark", 20),
            ],
        },
        CompDef {
            kind: TOPOPT_FLUID_CHT,
            name: "Fluid & CHT Cold-Plate TopOpt (Darcy-Brinkman)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "CHT",
            chrono: "TopOpt CHT: 2D staggered-MAC Darcy-Brinkman fluid & conjugate heat transfer",
            description: "2D Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization on a staggered MAC grid with exact coupled discrete adjoints, supporting Mode C MMA continuum optimization and Mode A implicit MMV channel capsules. Wire 'fluid' to a CFD Fluid Domain (cfd_domain) and optionally 'heat' to a thermal heat source network.",
            interfaces: vec![
                interface("fluid", Domain::Fluid, false, Side::Left),
                interface("heat", Domain::Heat, false, Side::Bottom),
            ],
            params: vec![
                choice("problem", "Benchmark problem", "Problem", FLUID_CHT_PROBLEMS, FLUID_CHT_PROBLEMS[0]),
                int("nx", "Cells along x", "Grid & Flow", 24),
                int("ny", "Cells along y", "Grid & Flow", 14),
                num("vol_frac", "Target fluid volume fraction", "Grid & Flow", "-", 0.45),
                num("reynolds", "Characteristic Reynolds number", "Grid & Flow", "-", 20.0),
                num("weight_pressure", "Pressure-drop Pareto weight", "Optimizer", "-", 0.5),
                int("max_iter", "Maximum iterations / evaluations", "Optimizer", 35),
            ],
        },
        CompDef {
            kind: TOPOPT_SOLID_ADV,
            name: "Continuum Structural TopOpt (Stress / Modal / Compliant / AM)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "STR",
            chrono: "TopOpt Solid: 2D unstructured Tri3 MMA (Stress / Langelaar AM / Compliant / Modal / Thermal)",
            description: "2D unstructured Tri3 continuum topology optimization driven by generalized MMA with exact discrete adjoints for qp-relaxed KS stress constraints, Langelaar 45-deg AM overhang filtering, 3-field robust compliant force inversion, RAMP/Pedersen modal eigenfrequency maximization, conductive heat spreading, and map-driven custom parts. Wire 'part' to an FE Solid Part (fe_solid) or FE Shell Part (fe_shell).",
            interfaces: vec![interface("part", Domain::Mech, false, Side::Left)],
            params: vec![
                choice("problem", "Structural / thermal benchmark", "Problem", SOLID_ADV_PROBLEMS, SOLID_ADV_PROBLEMS[0]),
                text("cad_asset", "Linked CAD assembly / geometry ID", "Domain & Mesh", "")
                    .help("Optional Project::assemblies or Project::geoms ID rasterized into the 2D active design domain and passive keep-in/keep-out masks."),
                int("nx", "Grid cells along x", "Domain & Mesh", 28),
                int("ny", "Grid cells along y", "Domain & Mesh", 14),
                num("vol_frac", "Target volume fraction", "Optimizer", "-", 0.45),
                num("r_min", "Filter radius (cells)", "Optimizer", "-", 1.6),
                num("sigma_allow_mpa", "Allowable von Mises stress", "Constraints", "MPa", 220.0),
                int("max_iter", "Maximum MMA iterations", "Optimizer", 40),
            ],
        },
        CompDef {
            kind: TOPOPT_WAVE,
            name: "Wave Inverse Design TopOpt (RF / Acoustics)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "WAV",
            chrono: "TopOpt Wave: 2D complex Helmholtz UPML + Wirtinger adjoint inverse design (RF / Acoustics)",
            description: "2D electromagnetic RF/photonics and acoustic wave inverse design using complex Helmholtz FEM with UPML terminations, exact Wirtinger adjoint sensitivities, density filtering, and Heaviside continuation. Wire 'waveguide' to an RF Waveguide 2D (rf_waveguide_2d) and/or 'acoustic' to an Acoustic Fluid Domain (ac_domain).",
            interfaces: vec![
                interface("waveguide", Domain::Magnetic, false, Side::Left),
                interface("acoustic", Domain::Acoustic, false, Side::Bottom),
            ],
            params: vec![
                choice("problem", "Wave inverse-design problem", "Problem", WAVE_PROBLEMS, WAVE_PROBLEMS[0]),
                int("nx", "Physical elements along x", "Mesh & Optimizer", 28),
                int("ny", "Physical elements along y", "Mesh & Optimizer", 14),
                num("vol_frac", "Maximum solid volume fraction", "Mesh & Optimizer", "-", 0.50),
                int("max_iter", "Maximum MMA iterations", "Mesh & Optimizer", 25),
            ],
        },
    ]
}

// ------------------------------------------------------------------------------------ param helpers

fn local_default(kind: &str, key: &str) -> Option<Value> {
    defs()
        .into_iter()
        .find(|d| d.kind == kind)
        .and_then(|d| d.param(key).map(|p| p.default.clone()))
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
    local_default(&p.comp.kind, key)
        .map(|v| v.display())
        .unwrap_or_default()
}

fn p_text(p: &P<'_>, key: &str) -> String {
    if p.comp.params.contains_key(key) {
        return p.text(key);
    }
    local_default(&p.comp.kind, key)
        .map(|v| v.display())
        .unwrap_or_default()
}

fn parse_search_method(s: &str) -> TopOptSearchMethod {
    if s.contains("cEHVI") || s.contains("BO +") {
        if s.contains("Hybrid") || s.contains("Polish") {
            TopOptSearchMethod::HybridBoThenAdjoint
        } else {
            TopOptSearchMethod::CascadeBoEhvi
        }
    } else if s.contains("NSGA") {
        TopOptSearchMethod::SurrogateNsga2
    } else if s.contains("CMA") {
        TopOptSearchMethod::CascadeCmaEs
    } else {
        TopOptSearchMethod::Auto
    }
}

// ------------------------------------------------------------------------------------ validation

pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project
        .components
        .iter()
        .filter(|c| is_topopt_comp(&c.kind))
        .collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: u32, msg: String| {
        out.push(Issue {
            error: true,
            comp: Some(id),
            conn: None,
            msg,
        });
    };

    for c in comps {
        let p = P {
            comp: c,
            project,
            case: 0,
        };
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
            TOPOPT_IPM_MOTOR => {
                if !has_connected_target(project, c.id, "machine", &["mag_domain_2d"]) {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'machine' interface to a 2D Magnetic Domain (mag_domain_2d) on the model map".into(),
                    );
                }
                for k in ["overspeed_factor", "min_bridge_mm", "sigma_allow_mpa"] {
                    check_pos(out, k);
                }
                if let Ok(ov) = p_num(&p, "overspeed_factor")
                    && !(ov >= 1.0 && ov <= 2.5)
                {
                    err(
                        out,
                        c.id,
                        "'overspeed_factor' must lie in [1.0, 2.5]".into(),
                    );
                }
                if let Ok(t) = p_num(&p, "pm_temp_c")
                    && !(-40.0..=260.0).contains(&t)
                {
                    err(
                        out,
                        c.id,
                        "'pm_temp_c' must lie in [-40, 260] degC".into(),
                    );
                }
                if p_int(&p, "max_evals").unwrap_or(0) < 4 {
                    err(out, c.id, "'max_evals' must be at least 4".into());
                }
                if p_int(&p, "init_doe").unwrap_or(0) < 2 {
                    err(out, c.id, "'init_doe' must be at least 2".into());
                }
                if let (Ok(m), Ok(d)) = (p_int(&p, "max_evals"), p_int(&p, "init_doe"))
                    && d > m
                {
                    err(out, c.id, "'init_doe' must not exceed 'max_evals'".into());
                }
            }
            TOPOPT_IMPLICIT_HOUSING => {
                if !has_connected_target(project, c.id, "part", &["fe_solid"]) {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'part' interface to an FE Solid Part (fe_solid) on the model map".into(),
                    );
                }
                for k in ["sigma_allow_mpa", "f1_min_hz", "mesh_size_mm"] {
                    check_pos(out, k);
                }
                if p_int(&p, "max_evals").unwrap_or(0) < 4 {
                    err(out, c.id, "'max_evals' must be at least 4".into());
                }
                if p_int(&p, "init_doe").unwrap_or(0) < 2 {
                    err(out, c.id, "'init_doe' must be at least 2".into());
                }
                if let (Ok(m), Ok(d)) = (p_int(&p, "max_evals"), p_int(&p, "init_doe"))
                    && d > m
                {
                    err(out, c.id, "'init_doe' must not exceed 'max_evals'".into());
                }
                if p_int(&p, "rebuild_bench_samples").unwrap_or(-1) < 0 {
                    err(
                        out,
                        c.id,
                        "'rebuild_bench_samples' must be >= 0".into(),
                    );
                }
            }
            TOPOPT_FLUID_CHT => {
                if !has_connected_target(project, c.id, "fluid", &["cfd_domain"]) {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'fluid' interface to a CFD Fluid Domain (cfd_domain) on the model map".into(),
                    );
                }
                check_nonneg(out, "reynolds");
                if p_int(&p, "nx").unwrap_or(0) < 8 || p_int(&p, "ny").unwrap_or(0) < 6 {
                    err(out, c.id, "grid requires nx >= 8 and ny >= 6".into());
                }
                if let Ok(vf) = p_num(&p, "vol_frac")
                    && !(vf > 0.05 && vf < 0.95)
                {
                    err(out, c.id, "'vol_frac' must lie in (0.05, 0.95)".into());
                }
                if let Ok(wp) = p_num(&p, "weight_pressure")
                    && !(0.0..=1.0).contains(&wp)
                {
                    err(
                        out,
                        c.id,
                        "'weight_pressure' must lie in [0.0, 1.0]".into(),
                    );
                }
                if p_int(&p, "max_iter").unwrap_or(0) < 2 {
                    err(out, c.id, "'max_iter' must be at least 2".into());
                }
            }
            TOPOPT_SOLID_ADV => {
                let connected_part = find_connected_part(project, c.id, "part", &["fe_solid", "fe_shell"]);
                if connected_part.is_none() {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'part' interface to an FE Solid Part or FE Shell Part on the model map".into(),
                    );
                } else if let Some(part) = connected_part
                    && p_choice(&p, "problem") == "Connected Part (from map)"
                {
                    let ext = extract_solid_2d_from_map(project, 0, part, 8, 4);
                    if ext.supports.is_empty() {
                        err(
                            out,
                            c.id,
                            format!(
                                "connected part '{}' has no supports: wire at least one 'fixed_support' to it",
                                part.name
                            ),
                        );
                    }
                    if ext.forces.is_empty() {
                        err(
                            out,
                            c.id,
                            format!(
                                "connected part '{}' has no loads: wire at least one 'force' or 'pressure' to it",
                                part.name
                            ),
                        );
                    }
                }
                for k in ["r_min", "sigma_allow_mpa"] {
                    check_pos(out, k);
                }
                if p_int(&p, "nx").unwrap_or(0) < 6 || p_int(&p, "ny").unwrap_or(0) < 4 {
                    err(out, c.id, "grid requires nx >= 6 and ny >= 4".into());
                }
                if let Ok(vf) = p_num(&p, "vol_frac")
                    && !(vf > 0.05 && vf < 0.95)
                {
                    err(out, c.id, "'vol_frac' must lie in (0.05, 0.95)".into());
                }
                if p_int(&p, "max_iter").unwrap_or(0) < 2 {
                    err(out, c.id, "'max_iter' must be at least 2".into());
                }
            }
            TOPOPT_WAVE => {
                let has_wg = has_connected_target(
                    project,
                    c.id,
                    "waveguide",
                    &[crate::pde::rf_topopt_comps::RF_WAVEGUIDE_2D],
                );
                let has_ac = has_connected_target(project, c.id, "acoustic", &["ac_domain"]);
                if !has_wg && !has_ac {
                    err(
                        out,
                        c.id,
                        "is not connected: wire 'waveguide' to an RF Waveguide 2D or 'acoustic' to an Acoustic Fluid Domain on the model map".into(),
                    );
                } else {
                    let mut active_problems: Vec<String> = Vec::new();
                    match c.params.get("problem") {
                        Some(Value::Param(pname)) => {
                            let pname = pname.trim();
                            if let Some(cp) = project
                                .cases
                                .choice_params
                                .iter()
                                .find(|cp| cp.name == pname)
                            {
                                if project.cases.cases.is_empty() {
                                    active_problems.extend(cp.values.iter().cloned());
                                } else {
                                    for (ci, cs) in project.cases.cases.iter().enumerate() {
                                        if cs.active
                                            && let Some(v) =
                                                cp.values.get(ci).or_else(|| cp.values.last())
                                        {
                                            active_problems.push(v.clone());
                                        }
                                    }
                                }
                            }
                        }
                        _ => {
                            active_problems.push(p_choice(&p, "problem"));
                        }
                    }
                    let needs_rf = active_problems.iter().any(|s| s.starts_with("RF "));
                    let needs_ac = active_problems.iter().any(|s| s.starts_with("Acoustic "));
                    if needs_rf && !has_wg {
                        err(
                            out,
                            c.id,
                            "RF wave problem requires wiring 'waveguide' to an RF Waveguide 2D (rf_waveguide_2d) on the model map".into(),
                        );
                    }
                    if needs_ac && !has_ac {
                        err(
                            out,
                            c.id,
                            "Acoustic wave problem requires wiring 'acoustic' to an Acoustic Fluid Domain (ac_domain) on the model map".into(),
                        );
                    }
                }
                if p_int(&p, "nx").unwrap_or(0) < 12 || p_int(&p, "ny").unwrap_or(0) < 6 {
                    err(out, c.id, "grid requires nx >= 12 and ny >= 6".into());
                }
                if let Ok(vf) = p_num(&p, "vol_frac")
                    && !(vf > 0.05 && vf < 0.98)
                {
                    err(out, c.id, "'vol_frac' must lie in (0.05, 0.98)".into());
                }
                if p_int(&p, "max_iter").unwrap_or(0) < 2 {
                    err(out, c.id, "'max_iter' must be at least 2".into());
                }
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------ result helpers

fn push_metric(res: &mut CaseResult, comp: &str, name: impl Into<String>, value: f64, unit: &str) {
    if value.is_finite() {
        res.metrics
            .push((comp.to_string(), name.into(), value, unit.to_string()));
    }
}

fn push_scalar_channel(res: &mut CaseResult, comp: &str, name: &str, unit: &str, value: f64) {
    if !value.is_finite() {
        return;
    }
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    let n = res.time.len();
    res.channels.push(ChannelMeta {
        comp: comp.into(),
        name: name.into(),
        unit: unit.into(),
    });
    res.data.push(vec![value; n]);
}

#[allow(clippy::too_many_arguments)]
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

/// Converts a row-major (`iy * nx + ix`) 2D scalar grid into a 2D `FieldResult` for the field viewer.
#[allow(clippy::too_many_arguments)]
fn grid_row_major_to_field(
    comp: &str,
    name: impl Into<String>,
    unit: impl Into<String>,
    bbox: ([f64; 2], [f64; 2]),
    nx: usize,
    ny: usize,
    data: &[f64],
    extra_lines: Vec<[[f32; 3]; 2]>,
) -> Option<FieldResult> {
    if nx == 0 || ny == 0 || data.len() != nx * ny {
        return None;
    }
    let dx = (bbox.1[0] - bbox.0[0]) / nx as f64;
    let dy = (bbox.1[1] - bbox.0[1]) / ny as f64;
    let ne = nx * ny;
    let mut verts = Vec::with_capacity(4 * ne);
    let mut tris = Vec::with_capacity(2 * ne);
    let mut vals = Vec::with_capacity(4 * ne);
    for iy in 0..ny {
        let y0 = (bbox.0[1] + iy as f64 * dy) as f32;
        let y1 = (bbox.0[1] + (iy + 1) as f64 * dy) as f32;
        for ix in 0..nx {
            let x0 = (bbox.0[0] + ix as f64 * dx) as f32;
            let x1 = (bbox.0[0] + (ix + 1) as f64 * dx) as f32;
            let base = verts.len() as u32;
            verts.extend([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]);
            tris.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
            let v = data[iy * nx + ix];
            let vf = if v.is_finite() { v as f32 } else { f32::NAN };
            vals.extend([[vf, 0.0]; 4]);
        }
    }
    let (x0, y0) = (bbox.0[0] as f32, bbox.0[1] as f32);
    let (x1, y1) = (bbox.1[0] as f32, bbox.1[1] as f32);
    let mut lines = vec![
        [[x0, y0, 0.0], [x1, y0, 0.0]],
        [[x1, y0, 0.0], [x1, y1, 0.0]],
        [[x1, y1, 0.0], [x0, y1, 0.0]],
        [[x0, y1, 0.0], [x0, y0, 0.0]],
    ];
    lines.extend(extra_lines);
    Some(FieldResult {
        comp: comp.into(),
        name: name.into(),
        unit: unit.into(),
        freqs: vec![0.0],
        verts,
        tris,
        kinds: vec![0; 2 * ne],
        lines,
        points: vec![],
        values: vec![vals],
        ..Default::default()
    })
}

/// Converts a column-major (`ix * ny + iy`) 2D scalar grid into a row-major (`iy * nx + ix`) buffer.
fn col_to_row_major(nx: usize, ny: usize, col_major: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for ix in 0..nx {
        for iy in 0..ny {
            out[iy * nx + ix] = col_major[ix * ny + iy];
        }
    }
    out
}

/// Converts a row-major (`iy * nx + ix`) 2D scalar grid into a column-major (`ix * ny + iy`) buffer.
fn row_to_col_major(nx: usize, ny: usize, row_major: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            out[ix * ny + iy] = row_major[iy * nx + ix];
        }
    }
    out
}

/// Emits a static 3D triangle mesh [`Visual::Body`] and single static pose frame into `res` so the
/// built-in 3D viewer (`RTab::Animation` / `view3d`) can also inspect optimized 3D implicit parts.
fn push_static_3d_visual(res: &mut CaseResult, comp_id: u32, mesh: &SurfaceMeshPreview) {
    if mesh.verts.is_empty() || mesh.tris.is_empty() {
        return;
    }
    let reach = mesh
        .verts
        .iter()
        .map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f64).sqrt())
        .fold(0.02_f64, f64::max);
    if res.frames.is_empty() {
        res.frames.push(Snapshot {
            t: 0.0,
            ..Default::default()
        });
    }
    let body_id = res.frames[0].bodies.len() as i32;
    res.frames[0]
        .bodies
        .push([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    res.visuals.push(Visual::Body {
        id: body_id,
        comp: comp_id,
        shape: 4,
        dims: [reach; 3],
        offset: [0.0; 3],
        color: [mesh.color[0], mesh.color[1], mesh.color[2]],
        name: mesh.label.clone(),
        surf: Some(Arc::new(TriSurf {
            verts: mesh.verts.clone(),
            tris: mesh.tris.clone(),
        })),
    });
    let scene_extent = (2.2 * reach).max(0.05);
    if res.visuals.len() == 1 {
        res.size = scene_extent;
    } else {
        res.size = res.size.max(scene_extent);
    }
}

/// Bilinearly samples a row-major (`iy * nx + ix`) 2D scalar field at world coordinates `(x, y)`.
fn sample_grid_row_major_bilinear(
    bbox: ([f64; 2], [f64; 2]),
    nx: usize,
    ny: usize,
    grid_rm: &[f64],
    x: f64,
    y: f64,
) -> f32 {
    if nx == 0 || ny == 0 || grid_rm.len() != nx * ny {
        return 0.0;
    }
    let lx = (bbox.1[0] - bbox.0[0]).max(1e-12);
    let ly = (bbox.1[1] - bbox.0[1]).max(1e-12);
    let u = ((x - bbox.0[0]) / lx * nx as f64 - 0.5).clamp(0.0, (nx - 1) as f64);
    let v = ((y - bbox.0[1]) / ly * ny as f64 - 0.5).clamp(0.0, (ny - 1) as f64);
    let i0 = (u.floor() as usize).min(nx - 1);
    let j0 = (v.floor() as usize).min(ny - 1);
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let fu = u - i0 as f64;
    let fv = v - j0 as f64;
    let v00 = grid_rm[j0 * nx + i0];
    let v10 = grid_rm[j0 * nx + i1];
    let v01 = grid_rm[j1 * nx + i0];
    let v11 = grid_rm[j1 * nx + i1];
    let val = (1.0 - fu) * (1.0 - fv) * v00
        + fu * (1.0 - fv) * v10
        + (1.0 - fu) * fv * v01
        + fu * fv * v11;
    if val.is_finite() { val as f32 } else { 0.0 }
}

/// Extrudes a 2D [`TopologySnapshot`]'s solid contours along `z in [0, thickness_m]`, optionally
/// maps a 2D `overlay_fields` scalar grid onto each 3D vertex `(x, y)`, attaches `snap.mesh_3d`
/// and `snap.extrusion_thickness_m`, and pushes a static 3D visual into `res` so the optimized
/// part renders in both `TopOptInspectorView` 3D and the main `View3D` viewport.
#[allow(clippy::too_many_arguments)]
fn attach_extruded_3d_preview(
    snap: &mut TopologySnapshot,
    thickness_m: f64,
    color: [u8; 4],
    label: &str,
    overlay_key: Option<(&str, &str)>,
    res: &mut CaseResult,
    comp_id: u32,
) {
    if !(thickness_m.is_finite() && thickness_m > 1e-12) || snap.contours.is_empty() {
        return;
    }
    let solid_polys: Vec<&ContourPoly> = snap
        .contours
        .iter()
        .filter(|c| {
            c.closed
                && c.pts.len() >= 3
                && !c.region.contains("air")
                && !c.region.contains("void")
        })
        .collect();
    let chosen: Vec<&ContourPoly> = if !solid_polys.is_empty() {
        solid_polys
    } else {
        snap.contours
            .iter()
            .filter(|c| c.closed && c.pts.len() >= 3)
            .collect()
    };
    if chosen.is_empty() {
        return;
    }
    let c2d: Vec<Contour2D> = chosen
        .into_iter()
        .map(|c| Contour2D {
            points: c.pts.clone(),
            closed: c.closed,
        })
        .collect();
    let mesh = extrude_contours_2d_to_mesh(&c2d, 0.0, thickness_m);
    if mesh.verts.is_empty() || mesh.tris.is_empty() {
        return;
    }
    let vertex_scalars = overlay_key.and_then(|(ov_key, ov_unit)| {
        let ov_grid = snap.overlay_fields.get(ov_key)?;
        if ov_grid.len() != snap.grid_nx * snap.grid_ny {
            return None;
        }
        let scalars: Vec<f32> = mesh
            .verts
            .iter()
            .map(|v| {
                sample_grid_row_major_bilinear(
                    snap.bbox_2d,
                    snap.grid_nx,
                    snap.grid_ny,
                    ov_grid,
                    v[0],
                    v[1],
                )
            })
            .collect();
        Some((scalars, ov_key, ov_unit))
    });
    let preview = build_surface_mesh_preview(&mesh, color, label, vertex_scalars);
    push_static_3d_visual(res, comp_id, &preview);
    snap.extrusion_thickness_m = Some(thickness_m);
    snap.mesh_3d = Some(preview);
}

/// Crisp Heaviside continuation schedule (`beta: 1 -> 2 -> 4 -> 8 -> 16`) scaled to `max_iter`.
fn sharp_beta_schedule(max_iter: usize) -> BetaSchedule {
    let start = (max_iter / 5).max(3);
    let span = max_iter.saturating_sub(start).max(4);
    let step = (span / 4).max(2);
    BetaSchedule {
        beta_init: 1.0,
        beta_max: 16.0,
        factor: 2.0,
        step_iters: step,
        start_iter: start,
    }
}

/// Mirrors a column-major (`ix * ny + iy`) half-domain (`y in [0, ly]`) field across `y = 0`
/// into a full symmetric (`y in [-ly, ly]`, `ny_full = 2 * ny`) column-major buffer.
fn mirror_y_col_major(nx: usize, ny: usize, half_col: &[f64], antisymmetric: bool) -> Vec<f64> {
    let ny_full = 2 * ny;
    let mut out = vec![0.0_f64; nx * ny_full];
    for ix in 0..nx {
        for iy in 0..ny {
            let v = half_col[ix * ny + iy];
            out[ix * ny_full + (ny + iy)] = v;
            out[ix * ny_full + (ny - 1 - iy)] = if antisymmetric { -v } else { v };
        }
    }
    out
}

/// Builds 2D engineering context annotations for a fluid / CHT MAC benchmark.
fn fluid_cht_annotations(prob: &FluidChtProblem, is_multi_die: bool) -> Vec<TopOptAnnotation2D> {
    let mut ann = Vec::new();
    let dx = prob.dx();
    let dy = prob.dy();
    let pad_x = (0.03 * prob.lx_m).max(dx);
    let pad_y = (0.03 * prob.ly_m).max(dy);

    let mut add_edge_ports = |bcs: &[FlowBoundaryBc], is_vertical: bool, fixed_coord: f64, inward_pos: bool| {
        let step = if is_vertical { dy } else { dx };
        let mut idx = 0usize;
        while idx < bcs.len() {
            let kind = match bcs[idx] {
                FlowBoundaryBc::Inlet { .. } => Some(true),
                FlowBoundaryBc::Outlet { .. } => Some(false),
                _ => None,
            };
            if let Some(is_inlet) = kind {
                let start = idx;
                while idx < bcs.len()
                    && matches!(
                        (is_inlet, bcs[idx]),
                        (true, FlowBoundaryBc::Inlet { .. })
                            | (false, FlowBoundaryBc::Outlet { .. })
                    )
                {
                    idx += 1;
                }
                let a = start as f64 * step;
                let b = idx as f64 * step;
                let (min, max) = if is_vertical {
                    let x0 = if inward_pos { fixed_coord } else { (fixed_coord - pad_x).max(0.0) };
                    let x1 = if inward_pos { (fixed_coord + pad_x).min(prob.lx_m) } else { fixed_coord };
                    ([x0, a], [x1, b])
                } else {
                    let y0 = if inward_pos { fixed_coord } else { (fixed_coord - pad_y).max(0.0) };
                    let y1 = if inward_pos { (fixed_coord + pad_y).min(prob.ly_m) } else { fixed_coord };
                    ([a, y0], [b, y1])
                };
                ann.push(TopOptAnnotation2D::PortZone {
                    min,
                    max,
                    label: if is_inlet { "Coolant Inlet".into() } else { "Coolant Outlet".into() },
                    color: if is_inlet {
                        [56, 189, 248, 175]
                    } else {
                        [251, 146, 60, 175]
                    },
                });
            } else {
                idx += 1;
            }
        }
    };

    add_edge_ports(&prob.west_bc, true, 0.0, true);
    add_edge_ports(&prob.east_bc, true, prob.lx_m, false);
    add_edge_ports(&prob.south_bc, false, 0.0, true);
    add_edge_ports(&prob.north_bc, false, prob.ly_m, false);

    for (k, &([x0, y0, x1, y1], q_flux)) in prob.heat_zones.iter().enumerate() {
        let label = if prob.heat_zones.len() > 1 {
            format!("SiC Die {} ({:.0} kW/m2)", k + 1, q_flux * 1e-3)
        } else {
            format!("Heat Source ({:.0} kW/m2)", q_flux * 1e-3)
        };
        ann.push(TopOptAnnotation2D::PortZone {
            min: [x0, y0],
            max: [x1, y1],
            label,
            color: [239, 68, 68, 110],
        });
    }

    if is_multi_die {
        for (k, center) in [
            [0.012, 0.012],
            [0.128, 0.012],
            [0.012, 0.068],
            [0.128, 0.068],
        ]
        .into_iter()
        .enumerate()
        {
            ann.push(TopOptAnnotation2D::PinHole {
                center,
                radius: 0.0032,
                keep_in_radius: Some(0.0085),
                label: if k == 0 { "M6 Bolt Boss".into() } else { String::new() },
            });
        }
    }
    ann
}

/// Builds 2D engineering context annotations for an RF waveguide problem.
fn rf_wave_annotations(prob: &RfTopOptProblem) -> Vec<TopOptAnnotation2D> {
    let dx = prob.length / prob.nx_phys.max(1) as f64;
    let dy = prob.width / prob.ny_phys.max(1) as f64;
    let p1_x = (prob.port1_offset_cells as f64 * dx).max(dx);
    let mut ann = vec![
        TopOptAnnotation2D::PortZone {
            min: [0.0, 0.0],
            max: [p1_x.min(0.18 * prob.length), prob.width],
            label: format!("Port 1 (TE{}0 In)", prob.mode_in),
            color: [56, 189, 248, 130],
        },
        TopOptAnnotation2D::PortZone {
            min: [prob.design_box[0], prob.design_box[2]],
            max: [prob.design_box[1], prob.design_box[3]],
            label: "Design Region".into(),
            color: [148, 163, 184, 55],
        },
    ];
    match prob.port2_placement {
        RfPort2Placement::RightWall => {
            let p2_w = (prob.port2_offset_cells as f64 * dx).max(dx).min(0.18 * prob.length);
            ann.push(TopOptAnnotation2D::PortZone {
                min: [(prob.length - p2_w).max(0.0), 0.0],
                max: [prob.length, prob.width],
                label: format!("Port 2 (TE{}0 Out)", prob.mode_out),
                color: [52, 211, 153, 130],
            });
        }
        RfPort2Placement::TopWall { port2_offset_cells } => {
            let p2_h = (port2_offset_cells as f64 * dy).max(dy).min(0.18 * prob.width);
            ann.push(TopOptAnnotation2D::PortZone {
                min: [0.0, (prob.width - p2_h).max(0.0)],
                max: [prob.length, prob.width],
                label: "Port 2 (Top Out)".into(),
                color: [52, 211, 153, 130],
            });
        }
    }
    ann
}

/// Builds 2D engineering context annotations for an acoustic muffler or sound barrier problem.
fn acoustic_wave_annotations(prob: &AcousticTopOptProblem) -> Vec<TopOptAnnotation2D> {
    let mut ann = Vec::new();
    match &prob.boundary {
        AcousticBoundaryConfig::Duct {
            port1_offset_cells,
            port2_offset_cells,
            ..
        } => {
            let dx = prob.length / prob.nx_phys.max(1) as f64;
            let p1 = (*port1_offset_cells as f64 * dx).max(dx).min(0.18 * prob.length);
            let p2 = (*port2_offset_cells as f64 * dx).max(dx).min(0.18 * prob.length);
            ann.push(TopOptAnnotation2D::PortZone {
                min: [0.0, 0.0],
                max: [p1, prob.height],
                label: "Inlet (Plane Wave)".into(),
                color: [56, 189, 248, 130],
            });
            ann.push(TopOptAnnotation2D::PortZone {
                min: [(prob.length - p2).max(0.0), 0.0],
                max: [prob.length, prob.height],
                label: "Outlet (Port 2)".into(),
                color: [52, 211, 153, 130],
            });
            for (k, &[x0, x1, y0, y1]) in prob.passive_air_boxes.iter().enumerate() {
                ann.push(TopOptAnnotation2D::PortZone {
                    min: [x0, y0],
                    max: [x1, y1],
                    label: if k == 0 { "Open Flow Corridor".into() } else { String::new() },
                    color: [125, 211, 252, 70],
                });
            }
        }
        AcousticBoundaryConfig::HalfSpaceBarrier {
            source_xy,
            listener_box,
            ..
        } => {
            ann.push(TopOptAnnotation2D::PinHole {
                center: *source_xy,
                radius: 0.025 * prob.length.min(prob.height),
                keep_in_radius: None,
                label: "Acoustic Source".into(),
            });
            ann.push(TopOptAnnotation2D::PortZone {
                min: [listener_box[0], listener_box[2]],
                max: [listener_box[1], listener_box[3]],
                label: "Quiet Listener Zone".into(),
                color: [52, 211, 153, 110],
            });
        }
    }
    ann
}

/// Converts a `TopologySnapshot` (with optional contours) into a 2D `FieldResult`.
fn snapshot_to_field(
    comp: &str,
    name: impl Into<String>,
    unit: impl Into<String>,
    snap: &TopologySnapshot,
    col_major: bool,
) -> Option<FieldResult> {
    let mut contour_lines = Vec::new();
    for poly in &snap.contours {
        if poly.pts.len() < 2 {
            continue;
        }
        for w in poly.pts.windows(2) {
            contour_lines.push([
                [w[0][0] as f32, w[0][1] as f32, 0.0],
                [w[1][0] as f32, w[1][1] as f32, 0.0],
            ]);
        }
        if poly.closed && poly.pts.len() >= 3 {
            let a = poly.pts[poly.pts.len() - 1];
            let b = poly.pts[0];
            contour_lines.push([[a[0] as f32, a[1] as f32, 0.0], [b[0] as f32, b[1] as f32, 0.0]]);
        }
    }
    if col_major {
        let rm = col_to_row_major(snap.grid_nx, snap.grid_ny, &snap.primary_field);
        grid_row_major_to_field(
            comp,
            name,
            unit,
            snap.bbox_2d,
            snap.grid_nx,
            snap.grid_ny,
            &rm,
            contour_lines,
        )
    } else {
        grid_row_major_to_field(
            comp,
            name,
            unit,
            snap.bbox_2d,
            snap.grid_nx,
            snap.grid_ny,
            &snap.primary_field,
            contour_lines,
        )
    }
}

/// Selects the winning feasible candidate (or fallback least-violating candidate) from a study.
fn select_winner(study: &TopOptStudyResult) -> Option<&TopOptCandidate> {
    if let Some(idx) = study.best_feasible_index {
        return study.candidates.get(idx);
    }
    study
        .candidates
        .iter()
        .min_by(|a, b| {
            b.highest_stage_reached
                .cmp(&a.highest_stage_reached)
                .then_with(|| a.max_violation.total_cmp(&b.max_violation))
        })
        .or(study.baseline_candidate.as_ref())
}

/// Wraps a continuum iterative run's morph snapshots and final state into a [`TopOptStudyResult`]
/// so the Topology & Pareto Morph Inspector can scrub geometry evolution, render smooth contours
/// and physics overlays, and display convergence traces and constraint margins uniformly.
#[allow(clippy::too_many_arguments)]
fn build_continuum_study_result(
    problem_name: impl Into<String>,
    obj_name: &str,
    obj_unit: &str,
    minimize: bool,
    obj_history: &[f64],
    constraints: Vec<ConstraintMargin>,
    metrics: BTreeMap<String, f64>,
    morph_steps: Vec<(usize, f64, TopologySnapshot)>,
    elapsed_ms: f64,
) -> TopOptStudyResult {
    let final_obj = obj_history.last().copied().unwrap_or(0.0);
    let max_viol = constraints
        .iter()
        .map(|c| c.violation)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_violation = if max_viol.is_finite() { max_viol } else { 0.0 };
    let feasible = constraints.iter().all(ConstraintMargin::is_feasible);

    let n_steps = morph_steps.len();
    let last_idx = n_steps.saturating_sub(1);
    let mut candidates = Vec::with_capacity(n_steps);
    for (idx, (iter_id, obj_val, snap)) in morph_steps.into_iter().enumerate() {
        let is_final = idx == last_idx;
        let step_ms = if n_steps > 1 {
            elapsed_ms * (idx as f64) / ((n_steps - 1) as f64)
        } else {
            elapsed_ms
        };
        if is_final {
            candidates.push(TopOptCandidate {
                id: iter_id,
                theta: Vec::new(),
                objectives: vec![final_obj],
                constraints: constraints.clone(),
                feasible,
                max_violation,
                highest_stage_reached: 0,
                metrics: metrics.clone(),
                elapsed_ms,
                snapshot: Some(snap),
            });
        } else {
            candidates.push(TopOptCandidate {
                id: iter_id,
                theta: Vec::new(),
                objectives: vec![obj_val],
                constraints: Vec::new(),
                feasible: true,
                max_violation: 0.0,
                highest_stage_reached: 0,
                metrics: snap.summary_metrics.clone(),
                elapsed_ms: step_ms,
                snapshot: Some(snap),
            });
        }
    }

    let baseline_candidate = (candidates.len() >= 2).then(|| candidates[0].clone());
    let best_feasible_index = (!candidates.is_empty() && feasible).then_some(last_idx);
    let pareto_indices = if !candidates.is_empty() && feasible {
        vec![last_idx]
    } else {
        Vec::new()
    };
    let convergence_best_obj0: Vec<(usize, f64)> = obj_history
        .iter()
        .enumerate()
        .map(|(i, &v)| (i + 1, v))
        .collect();
    let total_evals = obj_history.len().max(candidates.len());
    TopOptStudyResult {
        problem_name: problem_name.into(),
        objective_specs: vec![(obj_name.into(), minimize, obj_unit.into())],
        var_names: Vec::new(),
        baseline_candidate,
        candidates,
        pareto_indices,
        best_feasible_index,
        convergence_best_obj0,
        stage_eval_counts: vec![total_evals],
        stage_pass_counts: vec![if feasible { total_evals } else { 0 }],
        rebuild_success_count: total_evals,
        total_evals,
        total_elapsed_ms: elapsed_ms,
        uq_report: None,
    }
}

// ------------------------------------------------------------------------------------ 1. topopt_ipm_motor

fn run_topopt_ipm_motor(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let preset_str = p_choice(p, "preset");
    let mode_str = p_choice(p, "param_mode");
    let method_str = p_choice(p, "search_method");
    let max_evals = p_int(p, "max_evals")?.clamp(4, 400) as usize;
    let init_doe = p_int(p, "init_doe")?.clamp(2, max_evals as i32) as usize;
    let overspeed_factor = p_num(p, "overspeed_factor")?;
    let pm_temp_c = p_num(p, "pm_temp_c")?;
    let min_bridge_mm = p_num(p, "min_bridge_mm")?;
    let sigma_allow_mpa = p_num(p, "sigma_allow_mpa")?;
    let run_uq = p_int(p, "run_uq")? != 0;

    let mut spec = if preset_str.contains("Prius") {
        MotorTopOptSpec::prius_2010_ipm()
    } else {
        MotorTopOptSpec::ev_150kw_hairpin_ipm()
    };
    if let Some(md) = find_connected_part(p.project, p.comp.id, "machine", &["mag_domain_2d"]) {
        let ext = extract_ipm_motor_from_map(p.project, p.case, md, p.comp);
        if let Some(lz) = ext.stack_length_m
            && lz.is_finite()
            && lz > 1e-4
        {
            spec.stack_length_m = lz;
        }
        if let Some(rpm) = ext.speed_max_rpm
            && rpm.is_finite()
            && rpm > 10.0
        {
            spec.speed_max_rpm = rpm;
        }
        let turns_str = ext
            .winding_turns
            .map(|t| format!(", turns = {t}"))
            .unwrap_or_default();
        let i_str = ext
            .winding_peak_a
            .map(|a| format!(", I_pk = {a:.0} A"))
            .unwrap_or_default();
        let pm_str = ext
            .magnet_material
            .as_deref()
            .map(|m| format!(", PM = {m}"))
            .unwrap_or_default();
        log(&format!(
            "{comp}: connected machine '{}' (L_stack = {:.1} mm, speed_max = {:.0} rpm{turns_str}{i_str}{pm_str})",
            ext.machine_name,
            spec.stack_length_m * 1e3,
            spec.speed_max_rpm,
        ));
    }
    let (param_mode, topopt_mode) = if mode_str.contains("B-Spline") {
        (
            MotorParamMode::BSplineVShape {
                nu: 3,
                nv: 3,
                theta_margin_rad: 0.015,
            },
            TopOptMode::ImplicitLevelSet,
        )
    } else {
        (MotorParamMode::MmvVShape { n_layers: 1 }, TopOptMode::ImplicitMmv)
    };
    spec = spec.with_mode(param_mode);
    spec.overspeed_rpm = spec.speed_max_rpm * overspeed_factor;
    spec.pm_temp_c = pm_temp_c;
    spec.dfm.min_outer_bridge_m = min_bridge_mm * 1e-3;
    spec.sigma_allow_mpa = sigma_allow_mpa;

    // Balanced fast options so default 24-eval studies complete in seconds in release builds.
    let opts = MotorHarnessOptions {
        stator_mesh_size_m: 0.0038,
        rotor_mesh_size_m: 0.0030,
        stator_n_arc: 24,
        stator_n_rad: 8,
        rotor_n_arc: 24,
        rotor_n_rad: 8,
        rotor_refine_passes: 2,
        n_angles: 3,
        id_grid_n: 4,
        iq_grid_n: 4,
        effmap_n_speed: 17,
        effmap_n_torque: 15,
        snapshot_nx: 48,
        snapshot_ny: 48,
    };

    if let Some(cb) = progress {
        cb(0.05, "Building cached IPM stator mesh & WLTC ROPs");
    }
    let harness = CachedStatorMotorHarness::new(spec, opts)?;
    let search_method = parse_search_method(&method_str);
    let cfg = TopOptStudyConfig {
        mode: topopt_mode,
        method: search_method,
        max_evals,
        init_doe,
        batch_size: 4,
        seed: 42,
        enable_stage0_rejection: true,
        polish_best: matches!(search_method, TopOptSearchMethod::HybridBoThenAdjoint),
        polish_max_evals: 12,
        run_tolerance_uq: run_uq,
        uq_samples: 12,
        uq_rel_sigma: 0.015,
        store_snapshots: true,
    };

    if let Some(cb) = progress {
        cb(0.15, "Running cascaded IPM motor topology optimization");
    }
    let mut study = run_topopt_study(&harness, &cfg, cancel, None)?;
    if let Some(cb) = progress {
        cb(0.92, "Extracting full 360-deg IPM motor geometry, 3D stack & KPIs");
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
    }

    // Upgrade the winning candidate with the full 360-degree rotor + magnets + slotted stator +
    // hairpin windings snapshot and 3D extruded lamination stack for both TopOpt 3D and View3D.
    let winner_idx = study.best_feasible_index.or_else(|| {
        study
            .candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                b.highest_stage_reached
                    .cmp(&a.highest_stage_reached)
                    .then_with(|| a.max_violation.total_cmp(&b.max_violation))
            })
            .map(|(idx, _)| idx)
    });
    if let Some(idx) = winner_idx {
        let theta = study.candidates[idx].theta.clone();
        if !theta.is_empty() {
            let snap = study.candidates[idx]
                .snapshot
                .get_or_insert_with(TopologySnapshot::default);
            harness.render_full_motor_snapshot_and_3d(&theta, snap);
            if let Some(mesh_3d) = &snap.mesh_3d {
                push_static_3d_visual(res, p.comp.id, mesh_3d);
            }
        }
    } else if let Some(ref mut base) = study.baseline_candidate {
        let theta = base.theta.clone();
        if !theta.is_empty() {
            let snap = base.snapshot.get_or_insert_with(TopologySnapshot::default);
            harness.render_full_motor_snapshot_and_3d(&theta, snap);
            if let Some(mesh_3d) = &snap.mesh_3d {
                push_static_3d_visual(res, p.comp.id, mesh_3d);
            }
        }
    }

    let base_cand = study.baseline_candidate.as_ref();
    let best_cand = select_winner(&study);
    let feasible_count = study.candidates.iter().filter(|c| c.feasible).count();
    let pareto_count = study.pareto_indices.len();

    let baseline_mass = base_cand
        .and_then(|c| c.metrics.get("magnet_mass_kg").copied())
        .unwrap_or(f64::NAN);
    let best_mass = best_cand
        .and_then(|c| c.metrics.get("magnet_mass_kg").copied())
        .unwrap_or(f64::NAN);
    let mass_red_pct = if baseline_mass.is_finite() && best_mass.is_finite() && baseline_mass > 1e-12 {
        100.0 * (baseline_mass - best_mass) / baseline_mass
    } else {
        0.0
    };

    // Only report WLTC efficiency when Stage 3 actually executed and populated `wltc_eff_pct`.
    // Never fall back to `-objectives[0]`, which holds an infeasible gate penalty when Stage 3 is skipped.
    let cand_wltc_eff = |c: &TopOptCandidate| -> Option<f64> {
        c.metrics
            .get("wltc_eff_pct")
            .copied()
            .filter(|v| v.is_finite())
    };
    let baseline_eff = base_cand.and_then(cand_wltc_eff).unwrap_or(f64::NAN);
    let best_eff = best_cand.and_then(cand_wltc_eff).unwrap_or(f64::NAN);
    let p99_vm_mpa = best_cand
        .and_then(|c| {
            c.metrics.get("p99_von_mises_mpa").copied().or_else(|| {
                c.constraints
                    .iter()
                    .find(|cm| cm.name == "p99_von_mises_mpa")
                    .map(|cm| cm.measured)
            })
        })
        .unwrap_or(f64::NAN);
    let max_vm_mpa = best_cand
        .and_then(|c| c.metrics.get("max_von_mises_mpa").copied())
        .unwrap_or(f64::NAN);
    let min_demag_pct = best_cand
        .and_then(|c| c.metrics.get("min_demag_margin_pct").copied())
        .unwrap_or(f64::NAN);
    let rebuild_pct = if study.total_evals > 0 {
        100.0 * study.rebuild_success_count as f64 / study.total_evals as f64
    } else {
        0.0
    };

    if feasible_count == 0 {
        let stage_reached = best_cand.map(|c| c.highest_stage_reached).unwrap_or(0);
        let viol = best_cand.map(|c| c.max_violation).unwrap_or(f64::NAN);
        log(&format!(
            "{comp}: warning: 0 feasible candidates found in {} evals (best candidate reached stage {stage_reached}, max_violation = {viol:.3e})",
            study.total_evals
        ));
    }

    push_metric(res, comp, "baseline_magnet_mass_kg", baseline_mass, "kg");
    push_metric(res, comp, "best_magnet_mass_kg", best_mass, "kg");
    push_metric(res, comp, "magnet_mass_reduction_pct", mass_red_pct, "%");
    push_metric(res, comp, "baseline_wltc_eff_pct", baseline_eff, "%");
    push_metric(res, comp, "best_wltc_eff_pct", best_eff, "%");
    push_metric(res, comp, "p99_von_mises_mpa", p99_vm_mpa, "MPa");
    push_metric(res, comp, "max_von_mises_mpa", max_vm_mpa, "MPa");
    push_metric(res, comp, "min_demag_margin_pct", min_demag_pct, "%");
    push_metric(res, comp, "feasible_count", feasible_count as f64, "-");
    push_metric(res, comp, "pareto_count", pareto_count as f64, "-");
    push_metric(res, comp, "rebuild_success_pct", rebuild_pct, "%");

    push_scalar_channel(res, comp, "best_magnet_mass_kg", "kg", best_mass);
    push_scalar_channel(res, comp, "best_wltc_eff_pct", "%", best_eff);
    push_scalar_channel(res, comp, "magnet_mass_reduction_pct", "%", mass_red_pct);
    push_scalar_channel(res, comp, "p99_von_mises_mpa", "MPa", p99_vm_mpa);
    push_scalar_channel(res, comp, "max_von_mises_mpa", "MPa", max_vm_mpa);
    push_scalar_channel(res, comp, "min_demag_margin_pct", "%", min_demag_pct);

    if let Some(uq) = &study.uq_report {
        push_metric(res, comp, "uq_feasible_rate_pct", 100.0 * uq.feasible_rate, "%");
        push_metric(res, comp, "uq_reliability_beta", uq.reliability_beta, "-");
    }

    // Convergence curves
    if study.convergence_best_obj0.len() >= 2 {
        let evs: Vec<f64> = study.convergence_best_obj0.iter().map(|&(e, _)| e as f64).collect();
        let effs: Vec<f64> = study.convergence_best_obj0.iter().map(|&(_, v)| -v).collect();
        push_curve(res, comp, "best WLTC efficiency", "evaluation", "-", "%", evs, effs);
    }
    {
        let mut evs = Vec::new();
        let mut best_m = f64::INFINITY;
        let mut masses = Vec::new();
        for (i, c) in study.candidates.iter().enumerate() {
            if c.feasible && c.objectives.len() >= 2 && c.objectives[1] < best_m {
                best_m = c.objectives[1];
                evs.push((i + 1) as f64);
                masses.push(best_m);
            }
        }
        if let Some(&last_e) = evs.last()
            && (last_e as usize) < study.candidates.len()
        {
            evs.push(study.candidates.len() as f64);
            masses.push(best_m);
        }
        push_curve(res, comp, "best magnet mass", "evaluation", "-", "kg", evs, masses);
    }

    // Pareto front curve: WLTC efficiency [%] vs magnet mass [kg]
    if study.pareto_indices.len() >= 2 {
        let mut pts: Vec<(f64, f64)> = study
            .pareto_indices
            .iter()
            .filter_map(|&idx| {
                let c = &study.candidates[idx];
                if c.objectives.len() >= 2 {
                    Some((c.objectives[1], -c.objectives[0]))
                } else {
                    None
                }
            })
            .collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (px, py): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
        push_curve(res, comp, "Pareto front (WLTC eff vs magnet mass)", "magnet mass", "kg", "%", px, py);
    }

    // 2D rotor field visualization from winning (or baseline) snapshot
    if let Some(snap) = best_cand
        .and_then(|c| c.snapshot.as_ref())
        .or_else(|| base_cand.and_then(|c| c.snapshot.as_ref()))
    {
        let unit = if snap.primary_label.contains("mpa") {
            "MPa"
        } else if snap.primary_label.contains("_t") {
            "T"
        } else {
            "m"
        };
        if let Some(field) = snapshot_to_field(
            comp,
            format!("2D rotor field ({})", snap.primary_label),
            unit,
            snap,
            false,
        ) {
            res.fields.push(field);
        }
    }

    let fmt_opt = |v: f64, prec: usize, suffix: &str| -> String {
        if v.is_finite() {
            format!("{v:.prec$}{suffix}")
        } else {
            "N/A".into()
        }
    };
    log(&format!(
        "{comp}: {preset_str} [{mode_str}] ({} evals, {feasible_count} feasible, {pareto_count} Pareto): PM mass {} -> {} ({mass_red_pct:+.1}%), WLTC eff {} -> {}, stress p99 {} / max {}, demag {}",
        study.total_evals,
        fmt_opt(baseline_mass, 3, " kg"),
        fmt_opt(best_mass, 3, " kg"),
        fmt_opt(baseline_eff, 2, "%"),
        fmt_opt(best_eff, 2, "%"),
        fmt_opt(p99_vm_mpa, 1, " MPa"),
        fmt_opt(max_vm_mpa, 1, " MPa"),
        fmt_opt(min_demag_pct, 1, "%"),
    ));
    res.topopt = Some(study);
    Ok(())
}

/// Runs a Sobol lights-out SDF rebuild, watertight surface, and zero-inverted `Tet4` benchmark
/// on a [`GradedTpmsPanelTopOpt`] instance so TPMS reports the same telemetry as the gearbox housing.
fn run_tpms_rebuild_benchmark(
    prob: &GradedTpmsPanelTopOpt,
    n_samples: usize,
    cancel: &AtomicBool,
) -> (usize, usize, usize, usize, f64, f64, f64) {
    let bounds = prob.var_bounds();
    let d = bounds.len();
    let n = n_samples.max(1);
    let mut sobol = SobolSeq::new(d, true, 0x51A9_2D07_48B3_1C77);
    let unit_pts = sobol.draw(n);

    let mesh_params = MeshParams {
        shape: ElemShape::Tet4,
        size: (prob.mesh_size_m * 1.25).clamp(0.0055, 0.009),
        min_size: (prob.mesh_min_size_m * 1.25).clamp(0.0045, 0.0075),
        growth: 1.4,
    };

    let eval_sample = |u: &Vec<f64>| -> Option<(bool, bool, bool, f64, f64, f64)> {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let theta: Vec<f64> = bounds
            .iter()
            .enumerate()
            .map(|(j, (_, lo, hi))| lo + u[j] * (hi - lo))
            .collect();

        let tr = Instant::now();
        let built = prob.build_implicit(&theta);
        let rebuild_ms = tr.elapsed().as_secs_f64() * 1e3;

        let Ok((eff_sdf, bbox)) = built else {
            return Some((false, false, false, rebuild_ms, 0.0, 0.0));
        };
        let far_val = eff_sdf.eval(bbox[1]);
        let exact = far_val.is_finite() && far_val > 0.0;

        let ts = Instant::now();
        let surf = extract_surface_3d(&eff_sdf, bbox, 20, 12, 8, 0.0, 1);
        let surface_ms = ts.elapsed().as_secs_f64() * 1e3;
        let vol_m3 = surf.volume();
        let watertight = surf.is_watertight_manifold() && vol_m3.is_finite() && vol_m3 > 0.0;

        let tm = Instant::now();
        let sdf_fn = |pt: [f64; 3]| eff_sdf.eval(pt);
        let regs: [(u32, &(dyn Fn([f64; 3]) -> f64 + Sync)); 1] = [(1u32, &sdf_fn)];
        let mesh_res = mesh_implicit_multiregion_3d(&regs, (bbox[0], bbox[1]), &mesh_params, 0, None);
        let tet_ms = tm.elapsed().as_secs_f64() * 1e3;
        let zero_inv = mesh_res
            .ok()
            .is_some_and(|mesh| !mesh.elems.is_empty() && count_inverted_tets(&mesh) == 0);

        Some((exact, watertight, zero_inv, rebuild_ms, surface_ms, tet_ms))
    };

    let sample_results: Vec<Option<(bool, bool, bool, f64, f64, f64)>> =
        if n > 1 && rayon::current_thread_index().is_none() {
            unit_pts.par_iter().map(eval_sample).collect()
        } else {
            unit_pts.iter().map(eval_sample).collect()
        };

    let mut done = 0usize;
    let mut exact_builds = 0usize;
    let mut watertight_surfaces = 0usize;
    let mut zero_inverted_tet_meshes = 0usize;
    let mut sum_rebuild_ms = 0.0_f64;
    let mut sum_surface_ms = 0.0_f64;
    let mut sum_tet_ms = 0.0_f64;

    for (exact, watertight, zero_inv, rebuild_ms, surface_ms, tet_ms) in
        sample_results.into_iter().flatten()
    {
        done += 1;
        if exact {
            exact_builds += 1;
        }
        if watertight {
            watertight_surfaces += 1;
        }
        if zero_inv {
            zero_inverted_tet_meshes += 1;
        }
        sum_rebuild_ms += rebuild_ms;
        sum_surface_ms += surface_ms;
        sum_tet_ms += tet_ms;
    }

    let denom = done.max(1) as f64;
    (
        done,
        exact_builds,
        watertight_surfaces,
        zero_inverted_tet_meshes,
        sum_rebuild_ms / denom,
        sum_surface_ms / denom,
        sum_tet_ms / denom,
    )
}

// ------------------------------------------------------------------------------------ 2. topopt_implicit_housing

fn run_topopt_implicit_housing(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let kind_str = p_choice(p, "assembly_kind");
    let method_str = p_choice(p, "search_method");
    let max_evals = p_int(p, "max_evals")?.clamp(4, 300) as usize;
    let init_doe = p_int(p, "init_doe")?.clamp(2, max_evals as i32) as usize;
    let sigma_allow_mpa = p_num(p, "sigma_allow_mpa")?;
    let enable_modal = p_int(p, "enable_modal")? != 0;
    let f1_min_hz = p_num(p, "f1_min_hz")?;
    let mesh_size_mm = p_num(p, "mesh_size_mm")?;
    let rebuild_bench_samples = p_int(p, "rebuild_bench_samples")?.clamp(0, 200) as usize;

    let is_gearbox = kind_str.starts_with("Ribbed Gearbox");
    let connected_part = find_connected_part(p.project, p.comp.id, "part", &["fe_solid"]);
    let ext_3d = connected_part.map(|pt| extract_implicit_3d_from_map(p.project, p.case, pt));
    let tpms_specific_load_n = connected_part.and_then(|pt| {
        let mut sum = 0.0_f64;
        for w in find_wired_bcs(p.project, pt.id) {
            if w.comp.kind == "force" {
                let tag = format!("{} {}", w.part_iface, w.comp.name).to_ascii_lowercase();
                if tag.contains("tip") || tag.contains("panel") || tag.contains("tpms") {
                    let d = eval_vec3(p.project, p.case, w.comp, "dir");
                    let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if mag.is_finite() && mag > 0.0 {
                        sum += mag;
                    }
                }
            }
        }
        (sum > 0.0).then_some(sum)
    });

    let search_method = parse_search_method(&method_str);
    let cfg = TopOptStudyConfig {
        mode: if is_gearbox {
            TopOptMode::ImplicitMmv
        } else {
            TopOptMode::GradedTpms
        },
        method: search_method,
        max_evals,
        init_doe,
        batch_size: 4,
        seed: 73,
        enable_stage0_rejection: true,
        polish_best: false,
        polish_max_evals: 0,
        run_tolerance_uq: false,
        uq_samples: 0,
        uq_rel_sigma: 0.02,
        store_snapshots: true,
    };

    if let Some(cb) = progress {
        cb(0.10, "Running 3D implicit assembly topology optimization");
    }

    let mut gb_prob_opt: Option<GearboxHousingTopOpt> = None;
    let mut tpms_prob_opt: Option<GradedTpmsPanelTopOpt> = None;
    let mut study = if is_gearbox {
        let mut prob = GearboxHousingTopOpt::default();
        if let Some(ref ext) = ext_3d {
            if ext.e_pa.is_finite() && ext.e_pa > 0.0 {
                prob.e_pa = ext.e_pa;
            }
            if ext.nu.is_finite() && ext.nu > 0.0 && ext.nu < 0.499 {
                prob.nu = ext.nu;
            }
            if ext.rho_kg_m3.is_finite() && ext.rho_kg_m3 > 0.0 {
                prob.rho_kg_m3 = ext.rho_kg_m3;
            }
            if let Some(fr) = ext.bearing_radial_load_n
                && fr.is_finite()
                && fr > 0.0
            {
                prob.bearing_radial_load_n = fr;
            }
            if let Some(fa) = ext.bearing_axial_load_n
                && fa.is_finite()
                && fa > 0.0
            {
                prob.bearing_axial_load_n = fa;
            }
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, rho = {:.0} kg/m^3, {} support(s), F_rad = {:.0} N, F_ax = {:.0} N)",
                ext.part_name,
                prob.e_pa * 1e-9,
                prob.nu,
                prob.rho_kg_m3,
                ext.support_count,
                prob.bearing_radial_load_n,
                prob.bearing_axial_load_n,
            ));
        }
        prob.sigma_allow_pa = sigma_allow_mpa * 1e6;
        prob.enable_modal_stage = enable_modal;
        prob.min_freq_hz = f1_min_hz;
        // Align with GearboxHousingTopOpt::run_stage1 effective clamps ([9, 16] mm size, [6, 0.72*size] mm min_size).
        prob.mesh_size_m = (mesh_size_mm * 1e-3).clamp(0.009, 0.016);
        prob.mesh_min_size_m = (0.72 * prob.mesh_size_m).clamp(0.0060, 0.72 * prob.mesh_size_m);
        prob.mesh_refine_passes = if prob.mesh_size_m <= 0.012 { 1 } else { 0 };
        let s = run_topopt_study(&prob, &cfg, cancel, None)?;
        gb_prob_opt = Some(prob);
        s
    } else {
        let tpms_kind = if kind_str.contains("Schwarz") {
            TpmsKind::SchwarzP
        } else if kind_str.contains("Diamond") {
            TpmsKind::Diamond
        } else {
            TpmsKind::Gyroid
        };
        let mut prob = GradedTpmsPanelTopOpt::default();
        prob.name = kind_str.clone();
        prob.tpms_kind = tpms_kind;
        if let Some(ref ext) = ext_3d {
            if ext.e_pa.is_finite() && ext.e_pa > 0.0 {
                prob.e_pa = ext.e_pa;
            }
            if ext.nu.is_finite() && ext.nu > 0.0 && ext.nu < 0.499 {
                prob.nu = ext.nu;
            }
            if ext.rho_kg_m3.is_finite() && ext.rho_kg_m3 > 0.0 {
                prob.rho_kg_m3 = ext.rho_kg_m3;
            }
            if let Some(f_tpms) = tpms_specific_load_n {
                prob.load_n = f_tpms;
            } else if let Some(f_tot) = ext.total_load_n
                && f_tot.is_finite()
                && f_tot > 0.0
            {
                let has_bearing_tag = connected_part.is_some_and(|part| {
                    find_wired_bcs(p.project, part.id).iter().any(|w| {
                        w.comp.kind == "force"
                            && (w.comp.name.to_ascii_lowercase().contains("gear")
                                || w.comp.name.to_ascii_lowercase().contains("bearing")
                                || w.part_iface.to_ascii_lowercase().contains("bearing"))
                    })
                });
                if !has_bearing_tag {
                    prob.load_n = f_tot;
                } else {
                    log(&format!(
                        "{comp}: wired bearing/gear loads belong to the gearbox case; keeping TPMS cantilever panel load F_panel = {:.0} N",
                        prob.load_n
                    ));
                }
            }
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, rho = {:.0} kg/m^3, {} support(s), F_panel = {:.0} N)",
                ext.part_name,
                prob.e_pa * 1e-9,
                prob.nu,
                prob.rho_kg_m3,
                ext.support_count,
                prob.load_n,
            ));
        }
        prob.sigma_allow_pa = sigma_allow_mpa * 1e6;
        // Scale gearbox-nominal mesh_size_mm (14 mm default -> 3.92 mm) into GradedTpmsPanelTopOpt::run_stage1
        // effective clamps ([2.8, 4.2] mm size, [2.0, 0.72*size] mm min_size).
        prob.mesh_size_m = (mesh_size_mm * 1e-3 * 0.28).clamp(0.0028, 0.0042);
        prob.mesh_min_size_m = (0.72 * prob.mesh_size_m).clamp(0.0020, 0.72 * prob.mesh_size_m);
        let s = run_topopt_study(&prob, &cfg, cancel, None)?;
        tpms_prob_opt = Some(prob);
        s
    };

    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
    }

    // Replace the coarse Stage-0 preview mesh on the winning candidate with the high-resolution
    // faired surface mesh and 3D von Mises stress vertex coloring, and link any project CAD assembly.
    let linked_cad_id = ext_3d
        .as_ref()
        .and_then(|e| e.cad_assembly_name.clone())
        .or_else(|| p.project.assemblies.first().map(|a| a.name.clone()));
    let winner_idx = study.best_feasible_index.or_else(|| {
        study
            .candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                b.highest_stage_reached
                    .cmp(&a.highest_stage_reached)
                    .then_with(|| a.max_violation.total_cmp(&b.max_violation))
            })
            .map(|(idx, _)| idx)
    });
    if let Some(idx) = winner_idx {
        let theta = study.candidates[idx].theta.clone();
        if !theta.is_empty() {
            if let Some(cb) = progress {
                cb(0.80, "Extracting high-resolution faired 3D mesh & stress overlay");
            }
            let hi_res = if let Some(ref gb) = gb_prob_opt {
                gb.eval_winner_high_res_preview(&theta)
            } else if let Some(ref tpms) = tpms_prob_opt {
                tpms.eval_winner_high_res_preview(&theta)
            } else {
                None
            };
            if let Some((hi_mesh, extra_summary)) = hi_res {
                let snap = study.candidates[idx]
                    .snapshot
                    .get_or_insert_with(TopologySnapshot::default);
                for (k, v) in extra_summary {
                    snap.summary_metrics.insert(k, v);
                }
                snap.mesh_3d = Some(hi_mesh);
            }
        }
        if let Some(ref cad_id) = linked_cad_id
            && let Some(ref mut snap) = study.candidates[idx].snapshot
        {
            snap.cad_assembly_id = Some(cad_id.clone());
        }
    }
    if let Some(ref cad_id) = linked_cad_id
        && let Some(ref mut base) = study.baseline_candidate
        && let Some(ref mut snap) = base.snapshot
    {
        snap.cad_assembly_id = Some(cad_id.clone());
    }

    let base_cand = study.baseline_candidate.as_ref();
    let best_cand = select_winner(&study);
    let feasible_count = study.candidates.iter().filter(|c| c.feasible).count();
    let pareto_count = study.pareto_indices.len();

    // Read physical mass & compliance strictly from stage metrics (never from penalized fallback objectives).
    let baseline_mass = base_cand
        .and_then(|c| {
            c.objectives
                .first()
                .copied()
                .filter(|v| v.is_finite())
                .or_else(|| c.metrics.get("mass_kg").copied())
        })
        .unwrap_or(f64::NAN);
    let best_mass = best_cand
        .and_then(|c| {
            c.objectives
                .first()
                .copied()
                .filter(|v| v.is_finite())
                .or_else(|| c.metrics.get("mass_kg").copied())
        })
        .unwrap_or(f64::NAN);
    let mass_red_pct = if baseline_mass.is_finite() && best_mass.is_finite() && baseline_mass > 1e-12 {
        100.0 * (baseline_mass - best_mass) / baseline_mass
    } else {
        0.0
    };
    let best_comp = best_cand
        .and_then(|c| c.metrics.get("compliance_j").copied())
        .unwrap_or(f64::NAN);
    let max_vm_mpa = best_cand
        .and_then(|c| c.metrics.get("max_von_mises_mpa").copied())
        .unwrap_or(f64::NAN);

    if feasible_count == 0 {
        let stage_reached = best_cand.map(|c| c.highest_stage_reached).unwrap_or(0);
        let viol = best_cand.map(|c| c.max_violation).unwrap_or(f64::NAN);
        log(&format!(
            "{comp}: warning: 0 feasible candidates found in {} evals (best candidate reached stage {stage_reached}, max_violation = {viol:.3e})",
            study.total_evals
        ));
    }

    let (bench_n, exact_builds, watertight_surfaces, zero_inv_tets) = if rebuild_bench_samples > 0 {
        if let Some(cb) = progress {
            cb(0.85, "Running lights-out 3D SDF rebuild & watertightness benchmark");
        }
        if is_gearbox {
            let rep = run_lights_out_rebuild_benchmark(rebuild_bench_samples);
            push_metric(res, comp, "mean_rebuild_ms", rep.mean_rebuild_ms, "ms");
            push_metric(res, comp, "mean_surface_ms", rep.mean_surface_ms, "ms");
            push_metric(res, comp, "mean_tet_mesh_ms", rep.mean_tet_mesh_ms, "ms");
            (
                rep.n_samples,
                rep.exact_builds,
                rep.watertight_surfaces,
                rep.zero_inverted_tet_meshes,
            )
        } else if let Some(tpms_prob) = &tpms_prob_opt {
            let (done, eb, wt, zit, mr, ms, mt) =
                run_tpms_rebuild_benchmark(tpms_prob, rebuild_bench_samples, cancel);
            push_metric(res, comp, "mean_rebuild_ms", mr, "ms");
            push_metric(res, comp, "mean_surface_ms", ms, "ms");
            push_metric(res, comp, "mean_tet_mesh_ms", mt, "ms");
            (done, eb, wt, zit)
        } else {
            (0, study.rebuild_success_count, study.rebuild_success_count, 0)
        }
    } else {
        let zit = study
            .candidates
            .iter()
            .filter(|c| c.metrics.get("inverted_tets").copied() == Some(0.0))
            .count();
        (0, study.rebuild_success_count, study.rebuild_success_count, zit)
    };

    push_metric(res, comp, "rebuild_bench_samples", bench_n as f64, "-");
    push_metric(res, comp, "zero_inverted_tet_meshes", zero_inv_tets as f64, "-");
    push_metric(res, comp, "baseline_mass_kg", baseline_mass, "kg");
    push_metric(res, comp, "best_mass_kg", best_mass, "kg");
    push_metric(res, comp, "mass_reduction_pct", mass_red_pct, "%");
    push_metric(res, comp, "best_compliance_j", best_comp, "J");
    push_metric(res, comp, "max_von_mises_mpa", max_vm_mpa, "MPa");
    push_metric(res, comp, "feasible_count", feasible_count as f64, "-");
    push_metric(res, comp, "pareto_count", pareto_count as f64, "-");
    push_metric(res, comp, "exact_builds", exact_builds as f64, "-");
    push_metric(res, comp, "watertight_surfaces", watertight_surfaces as f64, "-");

    if let Some(f1) = best_cand.and_then(|c| c.metrics.get("f1_hz").copied()) {
        push_metric(res, comp, "f1_hz", f1, "Hz");
        push_scalar_channel(res, comp, "f1_hz", "Hz", f1);
    }

    push_scalar_channel(res, comp, "best_mass_kg", "kg", best_mass);
    push_scalar_channel(res, comp, "best_compliance_j", "J", best_comp);
    push_scalar_channel(res, comp, "max_von_mises_mpa", "MPa", max_vm_mpa);
    push_scalar_channel(res, comp, "exact_builds", "-", exact_builds as f64);
    push_scalar_channel(res, comp, "watertight_surfaces", "-", watertight_surfaces as f64);

    if study.convergence_best_obj0.len() >= 2 {
        let evs: Vec<f64> = study.convergence_best_obj0.iter().map(|&(e, _)| e as f64).collect();
        let ms: Vec<f64> = study.convergence_best_obj0.iter().map(|&(_, v)| v).collect();
        push_curve(res, comp, "best feasible mass", "evaluation", "-", "kg", evs, ms);
    }
    if study.pareto_indices.len() >= 2 {
        let mut pts: Vec<(f64, f64)> = study
            .pareto_indices
            .iter()
            .filter_map(|&idx| {
                let c = &study.candidates[idx];
                if c.objectives.len() >= 2 {
                    Some((c.objectives[0], c.objectives[1]))
                } else {
                    None
                }
            })
            .collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (px, py): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
        push_curve(res, comp, "Pareto front (compliance vs mass)", "mass", "kg", "J", px, py);
    }

    if let Some(snap) = best_cand
        .and_then(|c| c.snapshot.as_ref())
        .or_else(|| base_cand.and_then(|c| c.snapshot.as_ref()))
    {
        if let Some(field) = snapshot_to_field(
            comp,
            format!("2D mid-plane section ({})", snap.primary_label),
            "-",
            snap,
            false,
        ) {
            res.fields.push(field);
        }
        if let Some(mesh_3d) = &snap.mesh_3d {
            push_static_3d_visual(res, p.comp.id, mesh_3d);
        }
    }

    let comp_str = if best_comp.is_finite() {
        format!("{best_comp:.4e} J")
    } else {
        "N/A".into()
    };
    let vm_str = if max_vm_mpa.is_finite() {
        format!("{max_vm_mpa:.1} MPa")
    } else {
        "N/A".into()
    };
    log(&format!(
        "{comp}: {kind_str} ({} evals, {feasible_count} feasible, {pareto_count} Pareto): mass {baseline_mass:.3} -> {best_mass:.3} kg ({mass_red_pct:+.1}%), compliance {comp_str}, stress {vm_str}, rebuilds {exact_builds} (watertight {watertight_surfaces}, zero_inv_tets {zero_inv_tets})",
        study.total_evals
    ));
    res.topopt = Some(study);
    Ok(())
}

// ------------------------------------------------------------------------------------ 3. topopt_fluid_cht

/// Applies fluid thermophysical properties, inlet coolant temperature, and wired thermal power
/// scaling extracted from a connected `cfd_domain` (+ `cfd_inlet`, `cfd_body`, `th_heat_source`)
/// onto a [`FluidChtProblem`].
fn apply_fluid_cht_map_props(
    prob: &mut FluidChtProblem,
    ext: &ExtractedFluidCht,
    is_cht: bool,
    comp: &str,
    log: &mut dyn FnMut(&str),
) {
    let mut heat_scale_applied: Option<(f64, f64)> = None;
    if is_cht {
        if ext.fluid_rho.is_finite() && ext.fluid_rho > 0.0 {
            prob.rho_fluid_kg_m3 = ext.fluid_rho;
        }
        if ext.fluid_cp.is_finite() && ext.fluid_cp > 0.0 {
            prob.cp_j_kgk = ext.fluid_cp;
        }
        if ext.fluid_k.is_finite() && ext.fluid_k > 0.0 {
            prob.k_fluid_w_mk = ext.fluid_k;
        }
        if ext.t_inlet_k.is_finite() && ext.t_inlet_k > 100.0 {
            prob.t_inlet_ref_k = ext.t_inlet_k;
            for bc_list in [
                &mut prob.west_tbc,
                &mut prob.east_tbc,
                &mut prob.south_tbc,
                &mut prob.north_tbc,
            ] {
                for bc in bc_list.iter_mut() {
                    if let ThermalBoundaryBc::FixedTemp { temp_k } = bc {
                        *temp_k = ext.t_inlet_k;
                    }
                }
            }
            if let FluidChtObjective::WeightedPareto { ref mut t_ref_k, .. } = prob.objective {
                *t_ref_k = ext.t_inlet_k;
            }
        }
        let has_heat =
            !prob.heat_zones.is_empty() || prob.q_base_w_m2.iter().any(|&q| q.abs() > 0.0);
        if has_heat
            && let Some(pw) = ext.total_heat_w
            && pw.is_finite()
            && pw > 0.0
        {
            // Reference calibration power is 300 W so default cold-plate cases preserve calibrated
            // fluxes while scaling linearly with wired th_heat_source.P (e.g. 600 W -> 2x dT).
            let scale = pw / 300.0;
            if (scale - 1.0).abs() > 1e-6 {
                for q in &mut prob.q_base_w_m2 {
                    *q *= scale;
                }
                for (_, qf) in &mut prob.heat_zones {
                    *qf *= scale;
                }
            }
            heat_scale_applied = Some((pw, scale));
        }
    }

    let heat_str = match heat_scale_applied {
        Some((pw, sc)) => format!(", P_heat = {pw:.1} W ({sc:.3}x ref 300 W)"),
        None => ext
            .total_heat_w
            .map(|pw| format!(", P_heat = {pw:.1} W"))
            .unwrap_or_default(),
    };
    let flow_str = ext
        .inlet_mass_flow_kg_s
        .map(|m| format!(", m_dot = {m:.4} kg/s"))
        .unwrap_or_default();
    log(&format!(
        "{comp}: connected CFD domain '{}' (rho = {:.1} kg/m^3, cp = {:.0} J/(kg*K), k_f = {:.3} W/(m*K), T_in = {:.2} K{flow_str}{heat_str}, {} body/bodies)",
        ext.domain_name,
        ext.fluid_rho,
        ext.fluid_cp,
        ext.fluid_k,
        ext.t_inlet_k,
        ext.solid_body_count,
    ));
}

fn run_topopt_fluid_cht(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let prob_str = p_choice(p, "problem");
    let nx = p_int(p, "nx")?.clamp(8, 120) as usize;
    let ny = p_int(p, "ny")?.clamp(6, 100) as usize;
    let vol_frac = p_num(p, "vol_frac")?.clamp(0.05, 0.95);
    let reynolds = p_num(p, "reynolds")?.max(0.0);
    let weight_p = p_num(p, "weight_pressure")?.clamp(0.0, 1.0);
    let max_iter = p_int(p, "max_iter")?.clamp(2, 300) as usize;

    let ext_fluid = find_connected_part(p.project, p.comp.id, "fluid", &["cfd_domain"])
        .map(|dom| extract_fluid_cht_from_map(p.project, p.case, dom, p.comp));

    if prob_str.contains("Implicit Channel") {
        let mut phys = ImplicitChannelChtPhysics::cold_plate_capsules(nx, ny, vol_frac, 2)?;
        if let Some(ref ext) = ext_fluid {
            apply_fluid_cht_map_props(&mut phys.problem, ext, true, comp, log);
        }
        if reynolds > 1e-6 {
            phys.problem.include_convection = true;
            // Characteristic inlet height 0.024 m, peak inlet speed 0.02 m/s, using connected rho.
            let mu = (phys.problem.rho_fluid_kg_m3 * 0.02 * 0.024 / reynolds).clamp(1e-5, 1.0);
            let scale = (mu / phys.problem.mu_pa_s).clamp(0.05, 50.0);
            phys.problem.mu_pa_s = mu;
            phys.problem.alpha_max = (phys.problem.alpha_max * scale).clamp(1e4, 1e8);
        } else {
            phys.problem.include_convection = false;
        }

        let max_evals = max_iter.clamp(8, 200);
        let init_doe = (max_evals / 2).clamp(4, 16).min(max_evals);
        let cfg = TopOptStudyConfig {
            mode: TopOptMode::ImplicitMmv,
            method: TopOptSearchMethod::Auto,
            max_evals,
            init_doe,
            batch_size: 4,
            seed: 51,
            enable_stage0_rejection: true,
            polish_best: false,
            polish_max_evals: 0,
            run_tolerance_uq: false,
            uq_samples: 0,
            uq_rel_sigma: 0.02,
            store_snapshots: true,
        };
        if let Some(cb) = progress {
            cb(0.15, "Evaluating implicit CHT channel candidates");
        }
        let mut study = run_topopt_study(&phys, &cfg, cancel, None)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }

        // ImplicitChannelChtPhysics stores primary/overlay arrays in MAC col-major order without
        // contours. Normalize every snapshot to row-major (`iy * nx + ix`) and extract smooth
        // `rho = 0.5` Marching-Squares fluid-channel contours for the Topology Morph Inspector.
        let normalize_cht_snap = |snap: &mut TopologySnapshot| {
            let snx = snap.grid_nx;
            let sny = snap.grid_ny;
            if snx < 2 || sny < 2 || snap.primary_field.len() != snx * sny {
                return;
            }
            if snap.contours.is_empty() {
                snap.contours = extract_density_contours_2d(
                    snap.bbox_2d,
                    snx,
                    sny,
                    &snap.primary_field,
                    0.5,
                    "fluid_channel",
                );
            }
            snap.primary_field = col_to_row_major(snx, sny, &snap.primary_field);
            for arr in snap.overlay_fields.values_mut() {
                if arr.len() == snx * sny {
                    *arr = col_to_row_major(snx, sny, arr);
                }
            }
        };
        let ann_impl = fluid_cht_annotations(&phys.problem, false);
        if let Some(ref mut base) = study.baseline_candidate
            && let Some(ref mut snap) = base.snapshot
        {
            normalize_cht_snap(snap);
            snap.annotations_2d = ann_impl.clone();
        }
        for cand in &mut study.candidates {
            if let Some(ref mut snap) = cand.snapshot {
                normalize_cht_snap(snap);
                snap.annotations_2d = ann_impl.clone();
            }
        }
        let winner_idx = study.best_feasible_index.or_else(|| {
            study
                .candidates
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    b.highest_stage_reached
                        .cmp(&a.highest_stage_reached)
                        .then_with(|| a.max_violation.total_cmp(&b.max_violation))
                })
                .map(|(idx, _)| idx)
        });
        if let Some(idx) = winner_idx
            && let Some(ref mut snap) = study.candidates[idx].snapshot
        {
            attach_extruded_3d_preview(
                snap,
                phys.problem.depth_m,
                [72, 164, 232, 235],
                &prob_str,
                Some(("temperature_k", "K")),
                res,
                p.comp.id,
            );
        }

        let base_cand = study.baseline_candidate.as_ref();
        let best_cand = select_winner(&study);
        let base_dp = base_cand
            .filter(|c| c.highest_stage_reached >= 1)
            .and_then(|c| c.objectives.first().copied())
            .unwrap_or(f64::NAN);
        let best_dp = best_cand
            .filter(|c| c.highest_stage_reached >= 1)
            .and_then(|c| c.objectives.first().copied())
            .unwrap_or(f64::NAN);
        let best_t = best_cand
            .filter(|c| c.highest_stage_reached >= 1)
            .and_then(|c| c.objectives.get(1).copied())
            .unwrap_or(f64::NAN);
        let dp_red = if base_dp.is_finite() && best_dp.is_finite() && base_dp.abs() > 1e-12 {
            (base_dp - best_dp) / base_dp.abs()
        } else {
            0.0
        };
        let feasible_count = study.candidates.iter().filter(|c| c.feasible).count();
        let pareto_count = study.pareto_indices.len();

        push_metric(res, comp, "pressure_drop_pa", best_dp, "Pa");
        push_metric(res, comp, "peak_temp_k", best_t, "K");
        push_metric(res, comp, "dissipation_reduction_ratio", dp_red, "-");
        push_metric(res, comp, "feasible_count", feasible_count as f64, "-");
        push_metric(res, comp, "pareto_count", pareto_count as f64, "-");
        push_scalar_channel(res, comp, "pressure_drop_pa", "Pa", best_dp);
        push_scalar_channel(res, comp, "peak_temp_k", "K", best_t);

        if study.convergence_best_obj0.len() >= 2 {
            let evs: Vec<f64> = study.convergence_best_obj0.iter().map(|&(e, _)| e as f64).collect();
            let dps: Vec<f64> = study.convergence_best_obj0.iter().map(|&(_, v)| v).collect();
            push_curve(res, comp, "best pressure drop", "evaluation", "-", "Pa", evs, dps);
        }
        if study.pareto_indices.len() >= 2 {
            let mut pts: Vec<(f64, f64)> = study
                .pareto_indices
                .iter()
                .filter_map(|&idx| {
                    let c = &study.candidates[idx];
                    (c.objectives.len() >= 2).then_some((c.objectives[0], c.objectives[1]))
                })
                .collect();
            pts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (px, py): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
            push_curve(res, comp, "Pareto front (peak temp vs pressure drop)", "pressure drop", "Pa", "K", px, py);
        }

        if let Some(snap) = best_cand.and_then(|c| c.snapshot.as_ref()) {
            // Snapshots were normalized above to row-major (`iy * nx + ix`) with smooth contours.
            if let Some(f_rho) = snapshot_to_field(comp, "2D fluid density", "-", snap, false) {
                res.fields.push(f_rho);
            }
            if let Some(t_arr) = snap.overlay_fields.get("temperature_k") {
                if let Some(f_t) = grid_row_major_to_field(
                    comp,
                    "2D temperature field",
                    "K",
                    snap.bbox_2d,
                    snap.grid_nx,
                    snap.grid_ny,
                    t_arr,
                    vec![],
                ) {
                    res.fields.push(f_t);
                }
            }
            if let Some(v_arr) = snap.overlay_fields.get("velocity_mag_m_s") {
                if let Some(f_v) = grid_row_major_to_field(
                    comp,
                    "2D velocity magnitude",
                    "m/s",
                    snap.bbox_2d,
                    snap.grid_nx,
                    snap.grid_ny,
                    v_arr,
                    vec![],
                ) {
                    res.fields.push(f_v);
                }
            }
        }

        log(&format!(
            "{comp}: {prob_str} ({nx}x{ny}, {} evals, {feasible_count} feasible): dP = {best_dp:.2} Pa, T_peak = {best_t:.2} K",
            study.total_evals
        ));
        res.topopt = Some(study);
        return Ok(());
    }

    // Mode C continuum Darcy-Brinkman MMA optimization
    let t0 = Instant::now();
    if let Some(cb) = progress {
        cb(0.10, "Running Darcy-Brinkman fluid/CHT MMA optimization");
    }
    let is_multi_die = prob_str.contains("Multi-Die");
    let is_cht = prob_str.contains("Cold Plate");
    let mut prob = if prob_str.contains("Pipe Bend") {
        FluidChtProblem::pipe_bend_2d(nx, ny, vol_frac)
    } else if prob_str.contains("Diffuser") {
        FluidChtProblem::diffuser_2d(nx, ny, vol_frac)
    } else if is_multi_die {
        FluidChtProblem::cold_plate_multi_die_cht_2d(nx, ny, vol_frac)
    } else {
        FluidChtProblem::cold_plate_cht_2d(nx, ny, vol_frac)
    };

    if let Some(ref ext) = ext_fluid {
        apply_fluid_cht_map_props(&mut prob, ext, is_cht, comp, log);
    }

    if is_cht {
        if reynolds > 1e-6 {
            prob.include_convection = true;
            let u_ref = if is_multi_die { 0.025 } else { 0.02 };
            let mu = (prob.rho_fluid_kg_m3 * u_ref * 0.024 / reynolds).clamp(1e-5, 1.0);
            let scale = (mu / prob.mu_pa_s).clamp(0.05, 50.0);
            prob.mu_pa_s = mu;
            prob.alpha_max = (prob.alpha_max * scale).clamp(1e4, 1e8);
        } else {
            prob.include_convection = false;
        }
        prob.objective = FluidChtObjective::WeightedPareto {
            w_dp: weight_p,
            w_tks: 1.0 - weight_p,
            dp_ref_pa: 0.0,
            dt_ref_k: 0.0,
            t_ref_k: prob.t_inlet_ref_k,
            w_phi: 0.0,
            phi_ref_w: 1.0,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
    } else if reynolds > 1e-6 {
        prob.include_convection = true;
        // Characteristic inlet width 0.2 m, unit speed, mu = 1 Pa*s -> rho = Re / 0.2 (bounded for laminar stability).
        prob.rho_fluid_kg_m3 = (reynolds / 0.2).clamp(0.0, 400.0);
    }

    let beta_schedule = if is_multi_die {
        sharp_beta_schedule(max_iter)
    } else {
        BetaSchedule {
            beta_init: 1.0,
            beta_max: 8.0,
            factor: 2.0,
            step_iters: (max_iter / 3).max(5),
            start_iter: (max_iter / 3).max(5),
        }
    };
    prob.topopt_cfg = FluidChtTopOptConfig {
        max_iter,
        use_heaviside: true,
        beta_schedule,
        q_brinkman_stages: vec![(0, 0.01), (max_iter / 2, 0.1)],
        ..FluidChtTopOptConfig::default()
    };

    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
    }
    let sol = solve_fluid_cht_topopt(&prob)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let init_obj = sol.objective_history.first().copied().unwrap_or(sol.eval.objective_value);
    let final_obj = sol.objective_history.last().copied().unwrap_or(sol.eval.objective_value);
    let reduction = if init_obj.abs() > 1e-30 {
        (init_obj - final_obj) / init_obj.abs()
    } else {
        0.0
    };

    let iters: Vec<f64> = (1..=sol.objective_history.len()).map(|i| i as f64).collect();
    let obj_unit = if is_cht { "-" } else { "W" };
    push_curve(
        res,
        comp,
        "objective",
        "iteration",
        "-",
        obj_unit,
        iters.clone(),
        sol.objective_history.clone(),
    );
    push_curve(
        res,
        comp,
        "fluid volume fraction",
        "iteration",
        "-",
        "-",
        iters,
        sol.vol_frac_history.clone(),
    );

    push_metric(res, comp, "initial_objective", init_obj, obj_unit);
    push_metric(res, comp, "final_objective", final_obj, obj_unit);
    push_metric(res, comp, "dissipation_reduction_ratio", reduction, "-");
    push_metric(res, comp, "pressure_drop_pa", sol.eval.pressure_drop_pa, "Pa");
    push_metric(res, comp, "power_dissipation_w", sol.eval.power_dissipation_w, "W");
    push_metric(res, comp, "peak_temp_k", sol.eval.max_heated_temp_k, "K");
    push_metric(res, comp, "mean_heated_temp_k", sol.eval.mean_heated_temp_k, "K");
    push_metric(res, comp, "final_vol_frac", sol.final_vol_frac, "-");
    push_metric(res, comp, "mass_imbalance_rel", sol.eval.mass_imbalance_rel, "-");
    push_metric(res, comp, "energy_imbalance_rel", sol.eval.energy_imbalance_rel, "-");
    push_metric(res, comp, "iterations", sol.iterations as f64, "-");

    push_scalar_channel(res, comp, "pressure_drop_pa", "Pa", sol.eval.pressure_drop_pa);
    push_scalar_channel(res, comp, "power_dissipation_w", "W", sol.eval.power_dissipation_w);
    push_scalar_channel(res, comp, "peak_temp_k", "K", sol.eval.max_heated_temp_k);
    push_scalar_channel(res, comp, "dissipation_reduction_ratio", "-", reduction);

    let bbox = ([0.0, 0.0], [prob.lx_m, prob.ly_m]);
    let rho_rm = col_to_row_major(nx, ny, &sol.rho_phys);
    let contours_final = extract_density_contours_2d(bbox, nx, ny, &sol.rho_phys, 0.5, "fluid_channel");
    let vel_col: Vec<f64> = sol
        .eval
        .u_cell
        .iter()
        .zip(&sol.eval.v_cell)
        .map(|(u, v)| u.hypot(*v))
        .collect();
    let vel_rm = col_to_row_major(nx, ny, &vel_col);
    let temp_rm = col_to_row_major(nx, ny, &sol.eval.t_cell);

    let mut overlays = BTreeMap::new();
    overlays.insert("velocity_mag_m_s".into(), vel_rm.clone());
    if is_cht {
        overlays.insert("temperature_k".into(), temp_rm.clone());
    }
    let annotations = fluid_cht_annotations(&prob, is_multi_die);
    let mut snap = TopologySnapshot {
        bbox_2d: bbox,
        grid_nx: nx,
        grid_ny: ny,
        primary_field: rho_rm,
        primary_label: "fluid_density".into(),
        overlay_fields: overlays,
        contours: contours_final,
        summary_metrics: BTreeMap::from([
            ("pressure_drop_pa".into(), sol.eval.pressure_drop_pa),
            ("peak_temp_k".into(), sol.eval.max_heated_temp_k),
            ("final_vol_frac".into(), sol.final_vol_frac),
        ]),
        annotations_2d: annotations.clone(),
        ..Default::default()
    };
    let extrude_t = if is_cht {
        prob.depth_m
    } else {
        (0.12 * prob.lx_m.min(prob.ly_m)).max(0.005)
    };
    let cht_ov = if is_cht {
        Some(("temperature_k", "K"))
    } else {
        Some(("velocity_mag_m_s", "m/s"))
    };
    attach_extruded_3d_preview(
        &mut snap,
        extrude_t,
        [72, 164, 232, 235],
        &prob_str,
        cht_ov,
        res,
        p.comp.id,
    );
    if let Some(f_rho) = snapshot_to_field(comp, "2D fluid density", "-", &snap, false) {
        res.fields.push(f_rho);
    }
    if let Some(f_vel) = grid_row_major_to_field(comp, "2D velocity magnitude", "m/s", bbox, nx, ny, &vel_rm, vec![]) {
        res.fields.push(f_vel);
    }
    if is_cht
        && let Some(f_t) = grid_row_major_to_field(comp, "2D temperature field", "K", bbox, nx, ny, &temp_rm, vec![])
    {
        res.fields.push(f_t);
    }

    let mut c_metrics = BTreeMap::new();
    c_metrics.insert("pressure_drop_pa".into(), sol.eval.pressure_drop_pa);
    c_metrics.insert("power_dissipation_w".into(), sol.eval.power_dissipation_w);
    c_metrics.insert("peak_temp_k".into(), sol.eval.max_heated_temp_k);
    c_metrics.insert("final_vol_frac".into(), sol.final_vol_frac);
    let constraints = vec![ConstraintMargin::le(
        "fluid_vol_frac",
        sol.final_vol_frac,
        vol_frac + 1e-3,
        "-",
    )];

    let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
    let n_m = sol.morph_snapshots.len();
    for (idx, (it_id, obj_val, rho_col)) in sol.morph_snapshots.iter().enumerate() {
        if idx + 1 == n_m {
            break;
        }
        let vf_m = rho_col.iter().sum::<f64>() / (nx * ny).max(1) as f64;
        let m_snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: col_to_row_major(nx, ny, rho_col),
            primary_label: "fluid_density".into(),
            overlay_fields: BTreeMap::new(),
            contours: extract_density_contours_2d(bbox, nx, ny, rho_col, 0.5, "fluid_channel"),
            summary_metrics: BTreeMap::from([("final_vol_frac".into(), vf_m)]),
            annotations_2d: annotations.clone(),
            ..Default::default()
        };
        morph_steps.push((*it_id, *obj_val, m_snap));
    }
    if morph_steps.is_empty() {
        let init_rho = vec![vol_frac; nx * ny];
        let init_snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: init_rho.clone(),
            primary_label: "fluid_density".into(),
            overlay_fields: BTreeMap::new(),
            contours: extract_density_contours_2d(bbox, nx, ny, &init_rho, 0.5, "fluid_channel"),
            summary_metrics: BTreeMap::from([("final_vol_frac".into(), vol_frac)]),
            annotations_2d: annotations,
            ..Default::default()
        };
        morph_steps.push((0usize, init_obj, init_snap));
    }
    morph_steps.push((sol.iterations.max(1), final_obj, snap));
    res.topopt = Some(build_continuum_study_result(
        prob_str.clone(),
        "fluid_cht_objective",
        obj_unit,
        true,
        &sol.objective_history,
        constraints,
        c_metrics,
        morph_steps,
        elapsed_ms,
    ));

    log(&format!(
        "{comp}: {prob_str} ({nx}x{ny}, Re={reynolds:.1}, Vf={vol_frac:.2}): obj {init_obj:.4e} -> {final_obj:.4e} ({:.1}% reduction), dP={:.2} Pa, T_peak={:.2} K, {} iters",
        100.0 * reduction,
        sol.eval.pressure_drop_pa,
        sol.eval.max_heated_temp_k,
        sol.iterations
    ));
    Ok(())
}

// ------------------------------------------------------------------------------------ 4. topopt_solid_adv

/// Compacted 2D structured `Tri3` mesh over an arbitrary 4-connected active cell mask on
/// `bbox = ([x0, y0], [x1, y1])`. Inactive cells (such as an L-bracket's upper-right cutout or
/// void regions outside a linked CAD silhouette) are omitted completely so there are zero
/// disconnected DOFs or phantom cutout triangles in the FEM stiffness matrix.
struct MaskedTriMesh {
    nx: usize,
    ny: usize,
    mesh: Mesh,
    centroids: Vec<[f64; 3]>,
    cell_vols: Vec<f64>,
    active_coords: Vec<(usize, usize)>,
    grid_to_node: Vec<Option<usize>>,
}

impl MaskedTriMesh {
    fn build(
        nx: usize,
        ny: usize,
        bbox: ([f64; 2], [f64; 2]),
        raw_active: Option<&[bool]>,
    ) -> Result<Self, String> {
        let n_grid = nx * ny;
        let mut active = match raw_active {
            Some(m) if m.len() == n_grid => m.to_vec(),
            _ => vec![true; n_grid],
        };
        // Keep only the largest 4-connected active component so FEM matrices are never singular.
        let mut visited = vec![false; n_grid];
        let mut best_comp: Vec<usize> = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        let mut cur_comp = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                let idx = ix * ny + iy;
                if !active[idx] || visited[idx] {
                    continue;
                }
                visited[idx] = true;
                cur_comp.clear();
                queue.push_back((ix, iy));
                while let Some((cx, cy)) = queue.pop_front() {
                    cur_comp.push(cx * ny + cy);
                    for (nx_i, ny_i, ok) in [
                        (cx.wrapping_sub(1), cy, cx > 0),
                        (cx + 1, cy, cx + 1 < nx),
                        (cx, cy.wrapping_sub(1), cy > 0),
                        (cx, cy + 1, cy + 1 < ny),
                    ] {
                        if !ok {
                            continue;
                        }
                        let nidx = nx_i * ny + ny_i;
                        if active[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nx_i, ny_i));
                        }
                    }
                }
                if cur_comp.len() > best_comp.len() {
                    best_comp = cur_comp.clone();
                }
            }
        }
        if best_comp.is_empty() {
            return Err("active 2D TopOpt domain contains zero cells".into());
        }
        active.fill(false);
        for idx in best_comp {
            active[idx] = true;
        }

        let lx = (bbox.1[0] - bbox.0[0]).max(1e-9);
        let ly = (bbox.1[1] - bbox.0[1]).max(1e-9);
        let dx = lx / nx as f64;
        let dy = ly / ny as f64;
        let cell_vol = dx * dy;

        let mut nodes: Vec<[f64; 3]> = Vec::new();
        let mut grid_to_node = vec![None; (nx + 1) * (ny + 1)];
        let mut get_or_add_node = |gx: usize, gy: usize| -> u32 {
            let gidx = gx * (ny + 1) + gy;
            if let Some(id) = grid_to_node[gidx] {
                return id as u32;
            }
            let id = nodes.len();
            nodes.push([
                bbox.0[0] + gx as f64 * dx,
                bbox.0[1] + gy as f64 * dy,
                0.0,
            ]);
            grid_to_node[gidx] = Some(id);
            id as u32
        };

        let mut active_coords = Vec::new();
        let mut elems = Vec::new();
        let mut centroids = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                let gcell = ix * ny + iy;
                if !active[gcell] {
                    continue;
                }
                active_coords.push((ix, iy));
                let n00 = get_or_add_node(ix, iy);
                let n10 = get_or_add_node(ix + 1, iy);
                let n11 = get_or_add_node(ix + 1, iy + 1);
                let n01 = get_or_add_node(ix, iy + 1);
                elems.push(vec![n00, n10, n11]);
                elems.push(vec![n00, n11, n01]);
                centroids.push([
                    bbox.0[0] + (ix as f64 + 0.5) * dx,
                    bbox.0[1] + (iy as f64 + 0.5) * dy,
                    0.0,
                ]);
            }
        }
        let n_active = active_coords.len();
        let mut mesh = Mesh {
            nodes,
            elems,
            shape: ElemShape::Tri3,
            elem_region: vec![0; 2 * n_active],
            ..Default::default()
        };
        mesh.finalize();
        Ok(Self {
            nx,
            ny,
            mesh,
            centroids,
            cell_vols: vec![cell_vol; n_active],
            active_coords,
            grid_to_node,
        })
    }

    #[inline]
    fn n_active(&self) -> usize {
        self.active_coords.len()
    }

    #[inline]
    fn node_at(&self, gx: usize, gy: usize) -> Option<usize> {
        if gx <= self.nx && gy <= self.ny {
            self.grid_to_node[gx * (self.ny + 1) + gy]
        } else {
            None
        }
    }

    fn scatter_active_to_grid(&self, active_vals: &[f64], fill: f64) -> Vec<f64> {
        let mut out = vec![fill; self.nx * self.ny];
        for (&(ix, iy), &v) in self.active_coords.iter().zip(active_vals) {
            out[ix * self.ny + iy] = v;
        }
        out
    }

    fn gather_grid_to_active(&self, grid_col: &[f64]) -> Vec<f64> {
        self.active_coords
            .iter()
            .map(|&(ix, iy)| grid_col[ix * self.ny + iy])
            .collect()
    }

    fn cell_disp_fields_mm(&self, u: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n_grid = self.nx * self.ny;
        let mut ux = vec![0.0_f64; n_grid];
        let mut uy = vec![0.0_f64; n_grid];
        let mut mag = vec![0.0_f64; n_grid];
        for &(ix, iy) in &self.active_coords {
            let corners = [
                self.node_at(ix, iy),
                self.node_at(ix + 1, iy),
                self.node_at(ix + 1, iy + 1),
                self.node_at(ix, iy + 1),
            ];
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut cnt = 0.0;
            for n_opt in corners {
                if let Some(n) = n_opt
                    && 2 * n + 1 < u.len()
                {
                    sx += u[2 * n];
                    sy += u[2 * n + 1];
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                let vx = (sx / cnt) * 1e3;
                let vy = (sy / cnt) * 1e3;
                let c = ix * self.ny + iy;
                ux[c] = vx;
                uy[c] = vy;
                mag[c] = vx.hypot(vy);
            }
        }
        (ux, uy, mag)
    }

    fn cell_mode_mag(&self, phi: &[f64]) -> Vec<f64> {
        let n_grid = self.nx * self.ny;
        let mut out = vec![0.0_f64; n_grid];
        let mut peak = 0.0_f64;
        for &(ix, iy) in &self.active_coords {
            let corners = [
                self.node_at(ix, iy),
                self.node_at(ix + 1, iy),
                self.node_at(ix + 1, iy + 1),
                self.node_at(ix, iy + 1),
            ];
            let mut sm = 0.0;
            let mut cnt = 0.0;
            for n_opt in corners {
                if let Some(n) = n_opt
                    && 2 * n + 1 < phi.len()
                {
                    sm += phi[2 * n].hypot(phi[2 * n + 1]);
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                let v = sm / cnt;
                out[ix * self.ny + iy] = v;
                peak = peak.max(v);
            }
        }
        if peak > 1e-30 {
            for v in &mut out {
                *v /= peak;
            }
        }
        out
    }
}

#[inline]
fn apply_passive_density(rho_bar: &[f64], passive: &[Option<bool>]) -> Vec<f64> {
    rho_bar
        .iter()
        .zip(passive)
        .map(|(&r, p)| match p {
            Some(true) => 1.0,
            Some(false) => 1e-4,
            None => r,
        })
        .collect()
}

#[inline]
fn mask_passive_grad(grad: &mut [f64], passive: &[Option<bool>]) {
    for (g, p) in grad.iter_mut().zip(passive) {
        if p.is_some() {
            *g = 0.0;
        }
    }
}

#[inline]
fn expand_cells_to_tris(cell_rho: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(2 * cell_rho.len());
    for &r in cell_rho {
        out.push(r);
        out.push(r);
    }
    out
}

#[inline]
fn reduce_tris_to_cells(tri_grad: &[f64]) -> Vec<f64> {
    let nc = tri_grad.len() / 2;
    let mut out = Vec::with_capacity(nc);
    for c in 0..nc {
        out.push(tri_grad[2 * c] + tri_grad[2 * c + 1]);
    }
    out
}

fn run_topopt_solid_adv(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let t0 = Instant::now();
    let comp = p.comp.name.as_str();
    let prob_str = p_choice(p, "problem");
    let cad_asset_raw = p_text(p, "cad_asset");
    let cad_asset = cad_asset_raw.trim();
    let nx = p_int(p, "nx")?.clamp(6, 120) as usize;
    let ny = p_int(p, "ny")?.clamp(4, 80) as usize;
    let vol_frac = p_num(p, "vol_frac")?.clamp(0.05, 0.95);
    let r_min_cells = p_num(p, "r_min")?.max(0.5);
    let sigma_allow_mpa = p_num(p, "sigma_allow_mpa")?;
    let max_iter = p_int(p, "max_iter")?.clamp(2, 200) as usize;

    let connected_part = find_connected_part(p.project, p.comp.id, "part", &["fe_solid", "fe_shell"]);
    let part_cad_asset = connected_part
        .and_then(|pt| pt.cad_link.as_ref())
        .map(|l| l.assembly_id.trim())
        .filter(|s| !s.is_empty());
    let effective_cad_asset = if !cad_asset.is_empty() {
        Some(cad_asset)
    } else {
        part_cad_asset
    };

    let is_connected_map = prob_str.contains("Connected Part");
    let is_l_bracket = prob_str.contains("L-Bracket");
    let ny = if is_l_bracket && effective_cad_asset.is_none() {
        nx.max(ny).clamp(8, 80)
    } else {
        ny
    };
    let is_compliant = prob_str.contains("Compliant");
    let is_nominal_gripper = prob_str.contains("Nominal");
    let is_stress = prob_str.contains("Stress") || is_connected_map;
    let is_am = prob_str.contains("AM Overhang");
    let is_modal = prob_str.contains("Modal");
    let is_thermal = prob_str.contains("Thermal");

    let ext_opt = connected_part.map(|pt| extract_solid_2d_from_map(p.project, p.case, pt, nx, ny));

    let (default_lx, default_ly, default_thickness) = if is_l_bracket {
        (0.16, 0.16, 0.010)
    } else if is_compliant {
        (0.10, 0.05, 0.005)
    } else if is_modal {
        (0.24, 0.08, 0.010)
    } else if is_thermal {
        (0.10, 0.10 * (ny as f64 / nx as f64).clamp(0.4, 1.2), 0.005)
    } else {
        (0.20, 0.10, 0.010)
    };
    let thickness = ext_opt
        .as_ref()
        .map(|e| e.thickness)
        .filter(|&v| v.is_finite() && v > 1e-4)
        .unwrap_or(default_thickness);

    let n_grid = nx * ny;
    let mut bbox = ([0.0, 0.0], [default_lx, default_ly]);
    let mut active_mask = vec![true; n_grid];
    let mut grid_passive: Vec<Option<bool>> = vec![None; n_grid];
    let mut cad_fixed_cells: Vec<(usize, usize)> = Vec::new();
    let mut cad_load_cells: Vec<(usize, usize)> = Vec::new();
    let mut cad_assembly_id: Option<String> = None;

    let ext_has_void_cutout = ext_opt.as_ref().is_some_and(|e| {
        e.passive_col_major.len() == n_grid && e.passive_col_major.iter().any(|&v| v == 2)
    });

    if let Some(cad_id) = effective_cad_asset {
        let cad_mask = cad_assembly_to_domain_2d(p.project, cad_id, nx, ny)?;
        bbox = cad_mask.bbox;
        if cad_mask.passive.len() == n_grid {
            for (c, &pv) in cad_mask.passive.iter().enumerate() {
                match pv {
                    Some(false) => active_mask[c] = false,
                    Some(true) => grid_passive[c] = Some(true),
                    None => {}
                }
            }
        }
        cad_fixed_cells = cad_mask.fixed_cells;
        cad_load_cells = cad_mask.load_cells;
        cad_assembly_id = Some(cad_id.to_string());
    } else if let Some(ref ext) = ext_opt
        && (is_connected_map || ((is_l_bracket || is_stress || is_am) && ext_has_void_cutout))
    {
        bbox = ([0.0, 0.0], [ext.lx, ext.ly]);
        if ext.passive_col_major.len() == n_grid {
            for (c, &pv) in ext.passive_col_major.iter().enumerate() {
                match pv {
                    2 => active_mask[c] = false,
                    1 if is_connected_map => grid_passive[c] = Some(true),
                    _ => {}
                }
            }
        }
    } else if is_l_bracket {
        // True L-shaped continuum domain: omit the upper-right quadrant triangles completely
        // so the re-entrant corner at (0.4 L, 0.4 L) is a sharp physical boundary.
        let cut_x = ((0.40 * nx as f64).round() as usize).clamp(2, nx - 2);
        let cut_y = ((0.40 * ny as f64).round() as usize).clamp(2, ny - 2);
        for ix in 0..nx {
            for iy in 0..ny {
                if ix >= cut_x && iy >= cut_y {
                    active_mask[ix * ny + iy] = false;
                }
            }
        }
    }

    let lx = (bbox.1[0] - bbox.0[0]).max(1e-6);
    let ly = (bbox.1[1] - bbox.0[1]).max(1e-6);
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;

    let l_cut_x = ((0.40 * nx as f64).round() as usize).clamp(2, nx - 2);
    let l_cut_y = ((0.40 * ny as f64).round() as usize).clamp(2, ny - 2);
    let l_pin_x = bbox.0[0] + 0.90 * lx;
    let l_pin_y = bbox.0[1] + 0.5 * (l_cut_y as f64 * dy);
    let l_pin_r_boss = (0.075 * lx).max(1.5 * dx.max(dy));
    let l_pin_r_hole = 0.45 * l_pin_r_boss;

    if is_l_bracket && cad_assembly_id.is_none() {
        // Top bolted mounting flange (1 row) + solid circular pin boss around right tip load.
        for ix in 0..l_cut_x {
            grid_passive[ix * ny + (ny - 1)] = Some(true);
        }
        for ix in 0..nx {
            let xc = bbox.0[0] + (ix as f64 + 0.5) * dx;
            for iy in 0..ny {
                let c = ix * ny + iy;
                if !active_mask[c] {
                    continue;
                }
                let yc = bbox.0[1] + (iy as f64 + 0.5) * dy;
                if (xc - l_pin_x).hypot(yc - l_pin_y) <= l_pin_r_boss {
                    grid_passive[c] = Some(true);
                }
            }
        }
    }

    // Compliant gripper passive workpiece jaw cutout + solid actuator lug + solid jaw tip pad.
    let jaw_ix0 = ((0.80 * nx as f64).round() as usize)
        .min(nx.saturating_sub(2))
        .max(2);
    let jaw_iy = ((0.20 * ny as f64).round() as usize).clamp(2, ny.saturating_sub(2).max(2));
    if is_compliant && cad_assembly_id.is_none() {
        for ix in 0..nx {
            for iy in 0..ny {
                let c = ix * ny + iy;
                if ix >= jaw_ix0 && iy < jaw_iy {
                    grid_passive[c] = Some(false);
                } else if (ix >= jaw_ix0 && iy == jaw_iy) || (ix <= 1 && iy == 0) {
                    grid_passive[c] = Some(true);
                }
            }
        }
    }

    let mm = MaskedTriMesh::build(nx, ny, bbox, Some(&active_mask))?;
    let n_active = mm.n_active();
    let passive_active: Vec<Option<bool>> = mm
        .active_coords
        .iter()
        .map(|&(ix, iy)| grid_passive[ix * ny + iy])
        .collect();
    let r_min_m = r_min_cells * dx.max(dy);
    let cone = ConeFilter::new(&mm.centroids, &mm.cell_vols, r_min_m)?;

    let solver_opts = SolidSolverOptions::default();
    let mut cache = SolidSolverCache::default();

    let x0: Vec<f64> = passive_active
        .iter()
        .map(|p| match p {
            Some(true) => 1.0,
            Some(false) => 0.0,
            None => vol_frac,
        })
        .collect();
    let mut rho_phys_active = apply_passive_density(&x0, &passive_active);
    let obj_hist: Vec<f64>;
    let mut secondary_fields: Vec<(String, String, String, Vec<f64>)> = Vec::new();
    let mut constraints_final = Vec::new();
    let mut extra_metrics: BTreeMap<String, f64> = BTreeMap::new();
    let obj_label: &str;
    let obj_unit: &str;

    let region_name = if is_thermal {
        "copper_spreader"
    } else if is_compliant {
        "compliant_flexure"
    } else {
        "structural_steel"
    };

    // Lightweight per-iteration morph capture (downsampled to 10 crisp frames at completion).
    type RawMorph = (usize, f64, Vec<f64>, Option<(String, Vec<f64>)>, BTreeMap<String, f64>);
    let mut raw_morphs: Vec<RawMorph> = Vec::with_capacity(max_iter + 1);
    let mut annotations: Vec<TopOptAnnotation2D> = Vec::new();

    // Helper to collect fixed DOFs and nodal loads for structural bracket / L-bracket / CAD / map modes.
    let build_struct_bcs = |ws: &SolidFemWorkspace, f_x_n: f64, f_y_n: f64| -> (Vec<(usize, f64)>, Vec<f64>) {
        let mut fixed = Vec::new();
        let mut loads = vec![0.0; ws.ndof()];

        if is_connected_map
            && let Some(ref ext) = ext_opt
        {
            let mut fixed_dofs = std::collections::BTreeSet::new();
            for sup in &ext.supports {
                for &(ix, iy) in &sup.nodes {
                    if let Some(n) = mm.node_at(ix, iy) {
                        if sup.cx {
                            fixed_dofs.insert(2 * n);
                        }
                        if sup.cy {
                            fixed_dofs.insert(2 * n + 1);
                        }
                    }
                }
            }
            for d in fixed_dofs {
                fixed.push((d, 0.0));
            }
            for frc in &ext.forces {
                let valid_nodes: Vec<usize> = frc
                    .nodes
                    .iter()
                    .filter_map(|&(ix, iy)| mm.node_at(ix, iy))
                    .collect();
                if !valid_nodes.is_empty() {
                    let nf = valid_nodes.len() as f64;
                    for n in valid_nodes {
                        loads[2 * n] += frc.fx / nf;
                        loads[2 * n + 1] += frc.fy / nf;
                    }
                }
            }
        }

        if fixed.is_empty() && !cad_fixed_cells.is_empty() {
            let mut fixed_nodes = std::collections::BTreeSet::new();
            for &(ix, iy) in &cad_fixed_cells {
                for (gx, gy) in [(ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)] {
                    if let Some(n) = mm.node_at(gx, gy) {
                        fixed_nodes.insert(n);
                    }
                }
            }
            for n in fixed_nodes {
                fixed.push((2 * n, 0.0));
                fixed.push((2 * n + 1, 0.0));
            }
        }
        if fixed.is_empty() {
            if is_l_bracket {
                for gx in 0..=l_cut_x {
                    if let Some(n) = mm.node_at(gx, ny) {
                        fixed.push((2 * n, 0.0));
                        fixed.push((2 * n + 1, 0.0));
                    }
                }
            } else {
                for gy in 0..=ny {
                    if let Some(n) = mm.node_at(0, gy) {
                        fixed.push((2 * n, 0.0));
                        fixed.push((2 * n + 1, 0.0));
                    }
                }
            }
        }
        if fixed.is_empty() {
            // General fallback for arbitrary CAD masks: clamp leftmost active column of nodes.
            if let Some(min_x) = mm.active_coords.iter().map(|&(ix, _)| ix).min() {
                for gy in 0..=ny {
                    if let Some(n) = mm.node_at(min_x, gy) {
                        fixed.push((2 * n, 0.0));
                        fixed.push((2 * n + 1, 0.0));
                    }
                }
            }
        }

        let has_map_loads = loads.iter().any(|&v| v.abs() > 0.0);
        if !has_map_loads {
            let mut load_nodes: Vec<usize> = Vec::new();
            if !cad_load_cells.is_empty() {
                let mut lset = std::collections::BTreeSet::new();
                for &(ix, iy) in &cad_load_cells {
                    for (gx, gy) in [(ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)] {
                        if let Some(n) = mm.node_at(gx, gy) {
                            lset.insert(n);
                        }
                    }
                }
                load_nodes.extend(lset);
            } else if is_l_bracket {
                for (nid_i, pt) in mm.mesh.nodes.iter().enumerate() {
                    if (pt[0] - l_pin_x).hypot(pt[1] - l_pin_y) <= 0.65 * l_pin_r_boss {
                        load_nodes.push(nid_i);
                    }
                }
                if load_nodes.is_empty()
                    && let Some((best_n, _)) =
                        mm.mesh.nodes.iter().enumerate().min_by(|(_, a), (_, b)| {
                            (a[0] - l_pin_x)
                                .hypot(a[1] - l_pin_y)
                                .total_cmp(&(b[0] - l_pin_x).hypot(b[1] - l_pin_y))
                        })
                {
                    load_nodes.push(best_n);
                }
            } else {
                let mid_y = ny / 2;
                let mut ys = vec![mid_y.saturating_sub(1), mid_y, (mid_y + 1).min(ny)];
                ys.sort_unstable();
                ys.dedup();
                for gy in ys {
                    if let Some(n) = mm.node_at(nx, gy) {
                        load_nodes.push(n);
                    }
                }
            }
            if load_nodes.is_empty()
                && let Some(max_x) = mm.active_coords.iter().map(|&(ix, _)| ix).max()
            {
                for gy in 0..=ny {
                    if let Some(n) = mm.node_at(max_x + 1, gy) {
                        load_nodes.push(n);
                    }
                }
            }
            if !load_nodes.is_empty() {
                let nf = load_nodes.len() as f64;
                for n in load_nodes {
                    loads[2 * n] += f_x_n / nf;
                    loads[2 * n + 1] += f_y_n / nf;
                }
            }
        }
        (fixed, loads)
    };

    let ext_wired_force_xy: Option<(f64, f64)> = ext_opt.as_ref().and_then(|e| {
        if e.forces.is_empty() {
            return None;
        }
        let mut sx = 0.0;
        let mut sy = 0.0;
        for f in &e.forces {
            if f.fx.is_finite() {
                sx += f.fx;
            }
            if f.fy.is_finite() {
                sy += f.fy;
            }
        }
        (sx.hypot(sy) > 1e-12).then_some((sx, sy))
    });
    let fmt_force_label = |fx: f64, fy: f64| -> String {
        let mag = fx.hypot(fy);
        if mag >= 1e3 {
            format!("F = {:.1} kN", mag * 1e-3)
        } else {
            format!("F = {:.1} N", mag)
        }
    };
    let force_arrow_dir = |fx: f64, fy: f64, scale: f64| -> [f64; 2] {
        let mag = fx.hypot(fy);
        if mag > 1e-12 {
            [scale * fx / mag, scale * fy / mag]
        } else {
            [0.0, -scale]
        }
    };

    if is_stress {
        obj_label = "compliance";
        obj_unit = "J";
        let e0 = ext_opt
            .as_ref()
            .map(|e| e.e0)
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(200.0e9);
        let nu = ext_opt
            .as_ref()
            .map(|e| e.nu)
            .filter(|&v| v.is_finite() && v > 0.0 && v < 0.499)
            .unwrap_or(0.30);
        let ws = SolidFemWorkspace::new_elastic_only(&mm.mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp {
            p: 3.0,
            e0,
            e_min: 1e-9 * e0,
        };
        let (f_x, f_y) = ext_wired_force_xy
            .unwrap_or((0.0, if is_l_bracket { -3000.0 } else { -4000.0 }));
        let (fixed, loads) = build_struct_bcs(&ws, f_x, f_y);

        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, t = {:.1} mm, F = [{:.1}, {:.1}] N, {} support(s), {} force(s))",
                ext.part_name,
                e0 * 1e-9,
                nu,
                thickness * 1e3,
                f_x,
                f_y,
                ext.supports.len(),
                ext.forces.len(),
            ));
        }

        if is_connected_map
            && let Some(ref ext) = ext_opt
            && (!ext.supports.is_empty() || !ext.forces.is_empty())
        {
            for sup in &ext.supports {
                annotations.push(TopOptAnnotation2D::FixedEdge {
                    a: [
                        sup.bbox_xy[0] - ext.bounds_lo[0],
                        sup.bbox_xy[1] - ext.bounds_lo[1],
                    ],
                    b: [
                        sup.bbox_xy[2] - ext.bounds_lo[0],
                        sup.bbox_xy[3] - ext.bounds_lo[1],
                    ],
                    label: sup.name.clone(),
                });
            }
            for frc in &ext.forces {
                annotations.push(TopOptAnnotation2D::ForceArrow {
                    origin: [
                        frc.center_xy[0] - ext.bounds_lo[0],
                        frc.center_xy[1] - ext.bounds_lo[1],
                    ],
                    dir: force_arrow_dir(frc.fx, frc.fy, 0.20 * ly),
                    label: fmt_force_label(frc.fx, frc.fy),
                });
            }
        } else if is_l_bracket {
            annotations.push(TopOptAnnotation2D::FixedEdge {
                a: [bbox.0[0], bbox.1[1]],
                b: [bbox.0[0] + l_cut_x as f64 * dx, bbox.1[1]],
                label: "Top Mounting Flange".into(),
            });
            annotations.push(TopOptAnnotation2D::PinHole {
                center: [l_pin_x, l_pin_y],
                radius: l_pin_r_hole,
                keep_in_radius: Some(l_pin_r_boss),
                label: "Loaded Pin Boss".into(),
            });
            annotations.push(TopOptAnnotation2D::ForceArrow {
                origin: [l_pin_x, l_pin_y],
                dir: force_arrow_dir(f_x, f_y, 0.20 * ly),
                label: fmt_force_label(f_x, f_y),
            });
        } else {
            annotations.push(TopOptAnnotation2D::FixedEdge {
                a: [bbox.0[0], bbox.0[1]],
                b: [bbox.0[0], bbox.1[1]],
                label: "Fixed Support".into(),
            });
            annotations.push(TopOptAnnotation2D::ForceArrow {
                origin: [bbox.1[0], 0.5 * (bbox.0[1] + bbox.1[1])],
                dir: force_arrow_dir(f_x, f_y, 0.22 * ly),
                label: fmt_force_label(f_x, f_y),
            });
        }

        let sigma_allow_pa = sigma_allow_mpa * 1e6;
        let agg = StressAggregation::Ks {
            rho_ks: 10.0,
            sigma_ref: sigma_allow_pa,
        };
        let mut cfg = DensityMmaConfig::direct(max_iter, 2, 0.15);
        cfg.beta_schedule = Some(sharp_beta_schedule(max_iter));
        cfg.reset_on_beta_jump = true;
        cfg.progress_label = Some(if is_l_bracket {
            "L-Bracket qp-KS stress MMA iteration".into()
        } else {
            "Stress-constrained MMA iteration".into()
        });
        let filter = DensityFilter::Cone(cone);

        let mut c_scale = 1.0_f64;
        let mut last_stress_mpa = 0.0_f64;
        let mut last_ks_mpa = 0.0_f64;
        let mut last_vm_active = vec![0.0; n_active];
        let dg0_dcell: Vec<f64> = passive_active
            .iter()
            .map(|p| {
                if p.is_some() {
                    0.0
                } else {
                    1.0 / (n_active as f64 * vol_frac)
                }
            })
            .collect();

        let out = run_density_mma(
            &cfg,
            &filter,
            &x0,
            Some(cancel),
            progress,
            |_| false,
            |_| true,
            |it, rho_bar, _| {
                let rho_eff = apply_passive_density(rho_bar, &passive_active);
                let rho_tri = expand_cells_to_tris(&rho_eff);
                let comb = eval_compliance_and_ks_stress_unstructured(
                    &ws,
                    &rho_tri,
                    interp,
                    0.5,
                    agg,
                    &fixed,
                    None,
                    &loads,
                    true,
                    &solver_opts,
                    &mut cache,
                )?;
                if it == 0 {
                    c_scale = comb.compliance.abs().max(1e-12);
                }
                last_stress_mpa = comb.max_stress_pa * 1e-6;
                last_ks_mpa = comb.aggregated_stress_pa * 1e-6;
                for c in 0..n_active {
                    last_vm_active[c] = comb.elem_von_mises_pa[2 * c]
                        .max(comb.elem_von_mises_pa[2 * c + 1])
                        * 1e-6;
                }
                let vf_cur = rho_eff.iter().sum::<f64>() / n_active as f64;
                if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                    let vm_grid = mm.scatter_active_to_grid(&last_vm_active, 0.0);
                    raw_morphs.push((
                        it,
                        comb.compliance,
                        mm.scatter_active_to_grid(&rho_eff, 0.0),
                        Some(("von_mises_mpa".into(), vm_grid)),
                        BTreeMap::from([
                            ("max_von_mises_mpa".into(), last_stress_mpa),
                            ("ks_von_mises_mpa".into(), last_ks_mpa),
                            ("volume_fraction".into(), vf_cur),
                        ]),
                    ));
                }

                let f0 = comb.compliance / c_scale;
                let mut df0_dcell: Vec<f64> = reduce_tris_to_cells(&comb.d_compliance_d_rho)
                    .into_iter()
                    .map(|v| v / c_scale)
                    .collect();
                mask_passive_grad(&mut df0_dcell, &passive_active);
                let g0 = vf_cur / vol_frac - 1.0;
                let g1 = comb.aggregated_stress_pa / sigma_allow_pa - 1.0;
                let mut dg1_dcell: Vec<f64> = reduce_tris_to_cells(&comb.d_stress_d_rho)
                    .into_iter()
                    .map(|v| v / sigma_allow_pa)
                    .collect();
                mask_passive_grad(&mut dg1_dcell, &passive_active);

                Ok(DensityMmaEval {
                    mma_obj: f0,
                    record_obj: comb.compliance,
                    grad_rho_bar: df0_dcell,
                    constraints: vec![g0, g1],
                    constraint_grads_rho_bar: vec![dg0_dcell.clone(), dg1_dcell],
                })
            },
        )?;
        rho_phys_active = apply_passive_density(&out.rho_bar, &passive_active);
        obj_hist = out.history;

        let vf_end = rho_phys_active.iter().sum::<f64>() / n_active as f64;
        constraints_final.push(ConstraintMargin::le("volume_fraction", vf_end, vol_frac, "-"));
        constraints_final.push(ConstraintMargin::le(
            "ks_von_mises_mpa",
            last_ks_mpa,
            sigma_allow_mpa,
            "MPa",
        ));
        extra_metrics.insert("max_von_mises_mpa".into(), last_stress_mpa);
        extra_metrics.insert("ks_von_mises_mpa".into(), last_ks_mpa);
        extra_metrics.insert("volume_fraction".into(), vf_end);
        let vm_grid = mm.scatter_active_to_grid(&last_vm_active, 0.0);
        secondary_fields.push((
            "2D von Mises stress".into(),
            "MPa".into(),
            "von_mises_mpa".into(),
            col_to_row_major(nx, ny, &vm_grid),
        ));
    } else if is_am {
        obj_label = "compliance";
        obj_unit = "J";
        let e0 = ext_opt
            .as_ref()
            .map(|e| e.e0)
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(200.0e9);
        let nu = ext_opt
            .as_ref()
            .map(|e| e.nu)
            .filter(|&v| v.is_finite() && v > 0.0 && v < 0.499)
            .unwrap_or(0.30);
        let ws = SolidFemWorkspace::new_elastic_only(&mm.mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp {
            p: 3.0,
            e0,
            e_min: 1e-9 * e0,
        };
        let am_filter = LangelaarAmFilter::new_2d(nx, ny, BuildDirection::PosY)?;
        let (f_x, f_y) = ext_wired_force_xy
            .unwrap_or((0.0, if is_l_bracket { -3000.0 } else { -2000.0 }));
        let (fixed, loads) = build_struct_bcs(&ws, f_x, f_y);

        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, t = {:.1} mm, F = [{:.1}, {:.1}] N)",
                ext.part_name,
                e0 * 1e-9,
                nu,
                thickness * 1e3,
                f_x,
                f_y,
            ));
        }

        if is_l_bracket {
            annotations.push(TopOptAnnotation2D::FixedEdge {
                a: [bbox.0[0], bbox.1[1]],
                b: [bbox.0[0] + l_cut_x as f64 * dx, bbox.1[1]],
                label: "Top Mounting Flange".into(),
            });
            annotations.push(TopOptAnnotation2D::PinHole {
                center: [l_pin_x, l_pin_y],
                radius: l_pin_r_hole,
                keep_in_radius: Some(l_pin_r_boss),
                label: "Loaded Pin Boss".into(),
            });
            annotations.push(TopOptAnnotation2D::ForceArrow {
                origin: [l_pin_x, l_pin_y],
                dir: force_arrow_dir(f_x, f_y, 0.20 * ly),
                label: fmt_force_label(f_x, f_y),
            });
        } else {
            annotations.push(TopOptAnnotation2D::FixedEdge {
                a: [bbox.0[0], bbox.0[1]],
                b: [bbox.0[0], bbox.1[1]],
                label: "Fixed Support".into(),
            });
            annotations.push(TopOptAnnotation2D::ForceArrow {
                origin: [bbox.1[0], 0.5 * (bbox.0[1] + bbox.1[1])],
                dir: force_arrow_dir(f_x, f_y, 0.22 * ly),
                label: fmt_force_label(f_x, f_y),
            });
        }
        annotations.push(TopOptAnnotation2D::FixedEdge {
            a: [bbox.0[0], bbox.0[1]],
            b: [bbox.1[0], bbox.0[1]],
            label: "AM Build Plate (+Y, 45 deg)".into(),
        });

        let beta_sched = sharp_beta_schedule(max_iter);
        let mut c_scale = 1.0_f64;
        let mut last_am_diff = 0.0_f64;
        let mut last_disp_mag_col = vec![0.0_f64; n_grid];
        let dg0_dxi_active: Vec<f64> = passive_active
            .iter()
            .map(|p| {
                if p.is_some() {
                    0.0
                } else {
                    1.0 / (n_active as f64 * vol_frac)
                }
            })
            .collect();

        let (_, hist, _) = run_custom_mma_loop(
            &x0,
            max_iter,
            1,
            0.18,
            11,
            1e-3,
            1e-3,
            Some(cancel),
            progress,
            Some(if is_l_bracket {
                "L-Bracket Langelaar AM overhang MMA iteration"
            } else {
                "Langelaar AM overhang MMA iteration"
            }),
            |it, x_cur| {
                let x_tilde = cone.forward(x_cur);
                let beta = beta_sched.beta_at(it);
                let proj = HeavisideProjection::new(beta, 0.5)?;
                let x_proj = proj.forward(&x_tilde);
                let x_proj_grid = mm.scatter_active_to_grid(&x_proj, 0.0);
                let (xi_grid, am_state) = am_filter.forward_with_state(&x_proj_grid);
                let xi_raw = mm.gather_grid_to_active(&xi_grid);
                rho_phys_active = apply_passive_density(&xi_raw, &passive_active);
                let rho_tri = expand_cells_to_tris(&rho_phys_active);

                let (comp_res, dc_dtri) = eval_compliance_density(
                    &ws,
                    &rho_tri,
                    interp,
                    &fixed,
                    None,
                    &[LoadCase {
                        forces: &loads,
                        weight: 1.0,
                    }],
                    &solver_opts,
                    &mut cache,
                )?;
                if it == 0 {
                    c_scale = comp_res.compliance.abs().max(1e-12);
                }
                if let Some(u0) = comp_res.displacements.first() {
                    let (_, _, mag_col) = mm.cell_disp_fields_mm(u0);
                    last_disp_mag_col = mag_col;
                }
                last_am_diff = x_proj
                    .iter()
                    .zip(&rho_phys_active)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>()
                    / n_active as f64;
                let vf_cur = rho_phys_active.iter().sum::<f64>() / n_active as f64;
                if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                    raw_morphs.push((
                        it,
                        comp_res.compliance,
                        mm.scatter_active_to_grid(&rho_phys_active, 0.0),
                        Some(("disp_mag_mm".into(), last_disp_mag_col.clone())),
                        BTreeMap::from([
                            ("volume_fraction".into(), vf_cur),
                            ("am_filter_mean_shift".into(), last_am_diff),
                        ]),
                    ));
                }

                let f0 = comp_res.compliance / c_scale;
                let mut df0_dxi_act: Vec<f64> = reduce_tris_to_cells(&dc_dtri)
                    .into_iter()
                    .map(|v| v / c_scale)
                    .collect();
                mask_passive_grad(&mut df0_dxi_act, &passive_active);
                let df0_dxi_grid = mm.scatter_active_to_grid(&df0_dxi_act, 0.0);
                let df0_dproj_act =
                    mm.gather_grid_to_active(&am_filter.backward_with_state(&am_state, &df0_dxi_grid));
                let df0_dx = cone.backward(&proj.backward(&x_tilde, &df0_dproj_act));

                let g0 = vf_cur / vol_frac - 1.0;
                let dg0_dxi_grid = mm.scatter_active_to_grid(&dg0_dxi_active, 0.0);
                let dg0_dproj_act =
                    mm.gather_grid_to_active(&am_filter.backward_with_state(&am_state, &dg0_dxi_grid));
                let dg0_dx = cone.backward(&proj.backward(&x_tilde, &dg0_dproj_act));

                Ok(CustomMmaStep {
                    mma_obj: f0,
                    record_obj: comp_res.compliance,
                    grad_x: df0_dx,
                    constraints: vec![g0],
                    constraint_grads_x: vec![dg0_dx],
                })
            },
        )?;
        obj_hist = hist;
        let vf_end = rho_phys_active.iter().sum::<f64>() / n_active as f64;
        constraints_final.push(ConstraintMargin::le("printed_volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("volume_fraction".into(), vf_end);
        extra_metrics.insert("am_filter_mean_shift".into(), last_am_diff);
        secondary_fields.push((
            "2D displacement magnitude".into(),
            "mm".into(),
            "disp_mag_mm".into(),
            col_to_row_major(nx, ny, &last_disp_mag_col),
        ));
    } else if is_compliant {
        obj_label = "output_displacement";
        obj_unit = "m";
        let e0 = ext_opt
            .as_ref()
            .map(|e| e.e0)
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(3.0e9);
        let nu = ext_opt
            .as_ref()
            .map(|e| e.nu)
            .filter(|&v| v.is_finite() && v > 0.0 && v < 0.499)
            .unwrap_or(0.30);
        let ws = SolidFemWorkspace::new_elastic_only(&mm.mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp {
            p: 3.0,
            e0,
            e_min: 1e-9 * e0,
        };
        let mut fixed = Vec::new();
        // Bottom symmetry plane along the connected spine (y = 0, x <= jaw_x0): u_y = 0.
        // The workpiece jaw slot (x > jaw_x0) is open air so upper/lower jaws clamp freely.
        for gx in 0..=jaw_ix0 {
            if let Some(n) = mm.node_at(gx, 0) {
                fixed.push((2 * n + 1, 0.0));
            }
        }
        // Top-left support corner clamped.
        for gy in ny.saturating_sub(1)..=ny {
            if let Some(n) = mm.node_at(0, gy) {
                fixed.push((2 * n, 0.0));
                fixed.push((2 * n + 1, 0.0));
            }
        }
        let n_in = mm
            .node_at(0, 0)
            .ok_or_else(|| "compliant gripper missing actuator node (0, 0)".to_string())?;
        let n_out = mm
            .node_at(nx, jaw_iy)
            .ok_or_else(|| "compliant gripper missing jaw tip node".to_string())?;
        let dof_in = 2 * n_in;
        let dof_out = 2 * n_out + 1; // vertical jaw closing (u_y < 0 pinches workpiece at y = 0)

        let f_in_val = ext_opt
            .as_ref()
            .and_then(|e| {
                let pick = e
                    .forces
                    .iter()
                    .find(|f| {
                        let tag = format!("{} {}", f.name, f.part_iface).to_ascii_lowercase();
                        tag.contains("actuator")
                            || tag.contains("input")
                            || tag.contains("_in")
                            || tag.contains("in_")
                    })
                    .or_else(|| e.forces.first());
                pick.and_then(|f| {
                    let v = if f.fx.abs() > 1e-12 {
                        f.fx
                    } else {
                        f.fx.hypot(f.fy)
                    };
                    (v.is_finite() && v.abs() > 1e-12).then_some(v)
                })
            })
            .unwrap_or(1.0);

        let (k_in, k_out) = if let Some(ref ext) = ext_opt
            && !ext.springs.is_empty()
        {
            let mut in_idx: Option<usize> = None;
            let mut out_idx: Option<usize> = None;
            for (idx, sp) in ext.springs.iter().enumerate() {
                let tag = format!("{} {}", sp.name, sp.part_iface).to_ascii_lowercase();
                let iface_l = sp.part_iface.to_ascii_lowercase();
                if in_idx.is_none()
                    && (tag.contains("actuator")
                        || tag.contains("input")
                        || tag.contains("_in")
                        || tag.contains("in_")
                        || iface_l == "in")
                {
                    in_idx = Some(idx);
                } else if out_idx.is_none()
                    && (tag.contains("jaw")
                        || tag.contains("workpiece")
                        || tag.contains("output")
                        || tag.contains("out"))
                {
                    out_idx = Some(idx);
                }
            }
            if in_idx.is_none() {
                in_idx = (0..ext.springs.len()).find(|&idx| Some(idx) != out_idx);
            }
            if out_idx.is_none() {
                out_idx = (0..ext.springs.len()).find(|&idx| Some(idx) != in_idx);
            }
            let ki = in_idx
                .map(|i| ext.springs[i].k)
                .filter(|&k| k.is_finite() && k > 0.0)
                .unwrap_or(0.1 * e0 * thickness);
            let ko = out_idx
                .map(|i| ext.springs[i].k)
                .filter(|&k| k.is_finite() && k > 0.0)
                .unwrap_or(0.02 * e0 * thickness);
            (ki, ko)
        } else {
            (0.1 * e0 * thickness, 0.02 * e0 * thickness)
        };

        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E = {:.2} GPa, nu = {:.3}, t = {:.1} mm, F_in = {:.2} N, k_in = {:.3e} N/m, k_out = {:.3e} N/m)",
                ext.part_name,
                e0 * 1e-9,
                nu,
                thickness * 1e3,
                f_in_val,
                k_in,
                k_out,
            ));
        }

        let mut f_in = vec![0.0; ws.ndof()];
        f_in[dof_in] = f_in_val;
        let mut l_out = vec![0.0; ws.ndof()];
        l_out[dof_out] = 1.0;
        let springs = [
            PortSpring {
                dof: dof_in,
                stiffness: k_in,
            },
            PortSpring {
                dof: dof_out,
                stiffness: k_out,
            },
        ];

        let jaw_x0_m = bbox.0[0] + jaw_ix0 as f64 * dx;
        let jaw_y_m = bbox.0[1] + jaw_iy as f64 * dy;
        annotations.push(TopOptAnnotation2D::SymmetryAxis {
            a: [bbox.0[0], 0.0],
            b: [bbox.1[0], 0.0],
            label: "Symmetry Axis (y = 0)".into(),
        });
        annotations.push(TopOptAnnotation2D::FixedEdge {
            a: [bbox.0[0], ly - dy],
            b: [bbox.0[0], ly],
            label: "Clamped Anchor".into(),
        });
        annotations.push(TopOptAnnotation2D::FixedEdge {
            a: [bbox.0[0], -ly],
            b: [bbox.0[0], -(ly - dy)],
            label: String::new(),
        });
        annotations.push(TopOptAnnotation2D::ForceArrow {
            origin: [bbox.0[0], 0.0],
            dir: [0.16 * lx, 0.0],
            label: "Actuator F_in".into(),
        });
        annotations.push(TopOptAnnotation2D::ForceArrow {
            origin: [bbox.1[0], jaw_y_m],
            dir: [0.0, -0.22 * ly],
            label: "Jaw Clamp".into(),
        });
        annotations.push(TopOptAnnotation2D::ForceArrow {
            origin: [bbox.1[0], -jaw_y_m],
            dir: [0.0, 0.22 * ly],
            label: String::new(),
        });
        annotations.push(TopOptAnnotation2D::PortZone {
            min: [jaw_x0_m, -jaw_y_m],
            max: [bbox.1[0], jaw_y_m],
            label: "Workpiece Slot".into(),
            color: [245, 158, 11, 90],
        });

        let beta_sched = sharp_beta_schedule(max_iter);
        let triplet = RobustTriplet::new(0.62, 0.50, 0.38)?;

        let mut u_scale = 1.0_f64;
        let mut last_u_out = 0.0_f64;
        let mut last_vf_dil = vol_frac;
        let mut last_u_vec = vec![0.0_f64; ws.ndof()];
        let mut cache_e = cache;
        let mut cache_i = SolidSolverCache::default();
        let mut cache_d = SolidSolverCache::default();
        let zeros = vec![0.0; n_active];
        let dg0_d: Vec<f64> = passive_active
            .iter()
            .map(|p| {
                if p.is_some() {
                    0.0
                } else {
                    1.0 / (n_active as f64 * vol_frac)
                }
            })
            .collect();

        let eval_field = |rho_c: &[f64],
                          cache: &mut SolidSolverCache|
         -> Result<(f64, Vec<f64>, Vec<f64>), String> {
            let rho_eff = apply_passive_density(rho_c, &passive_active);
            let rho_tri = expand_cells_to_tris(&rho_eff);
            let mut moduli = Vec::with_capacity(rho_tri.len());
            let mut dmod = Vec::with_capacity(rho_tri.len());
            for &r in &rho_tri {
                let (e, de) = interp.eval(r);
                moduli.push(e);
                dmod.push(de);
            }
            let r = eval_compliant_mechanism_unstructured(
                &ws,
                &moduli,
                &fixed,
                None,
                &f_in,
                &l_out,
                &springs,
                &solver_opts,
                cache,
            )?;
            let du_dtri: Vec<f64> = r.d_u_out_d_e.iter().zip(&dmod).map(|(a, b)| a * b).collect();
            let mut g_cell = reduce_tris_to_cells(&du_dtri);
            mask_passive_grad(&mut g_cell, &passive_active);
            Ok((r.u_out, g_cell, r.displacements))
        };

        let (_, hist, _) = run_custom_mma_loop(
            &x0,
            max_iter,
            1,
            0.15,
            11,
            1e-3,
            1e-3,
            Some(cancel),
            progress,
            Some(if is_nominal_gripper {
                "Compliant gripper (nominal 1-field) MMA iteration"
            } else {
                "Compliant micro-gripper (robust 3-field) MMA iteration"
            }),
            |it, x_cur| {
                let x_tilde = cone.forward(x_cur);
                let beta = beta_sched.beta_at(it);

                if is_nominal_gripper {
                    let proj = HeavisideProjection::new(beta, 0.5)?;
                    let rho_nom = proj.forward(&x_tilde);
                    let (u_nom, g_nom, u_vec) = eval_field(&rho_nom, &mut cache_i)?;
                    if it == 0 {
                        u_scale = u_nom.abs().max(1e-9);
                    }
                    rho_phys_active = apply_passive_density(&rho_nom, &passive_active);
                    last_u_out = u_nom;
                    last_vf_dil = rho_phys_active.iter().sum::<f64>() / n_active as f64;
                    last_u_vec = u_vec;

                    if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                        let (_, _, mag_half) = mm.cell_disp_fields_mm(&last_u_vec);
                        raw_morphs.push((
                            it,
                            u_nom,
                            mm.scatter_active_to_grid(&rho_phys_active, 0.0),
                            Some(("disp_mag_mm".into(), mag_half)),
                            BTreeMap::from([
                                ("output_displacement_m".into(), last_u_out),
                                ("volume_fraction".into(), last_vf_dil),
                            ]),
                        ));
                    }

                    let df_nom: Vec<f64> = g_nom.into_iter().map(|v| v / u_scale).collect();
                    let df0_dx = cone.backward(&proj.backward(&x_tilde, &df_nom));
                    let g0 = last_vf_dil / vol_frac - 1.0;
                    let dg0_dx = cone.backward(&proj.backward(&x_tilde, &dg0_d));

                    Ok(CustomMmaStep {
                        mma_obj: u_nom / u_scale,
                        record_obj: u_nom,
                        grad_x: df0_dx,
                        constraints: vec![g0],
                        constraint_grads_x: vec![dg0_dx],
                    })
                } else {
                    let (rho_e, rho_i, rho_d) = triplet.forward(beta, &x_tilde);
                    let ((res_e, res_i), res_d) = if rayon::current_thread_index().is_none() {
                        rayon::join(
                            || {
                                rayon::join(
                                    || eval_field(&rho_e, &mut cache_e),
                                    || eval_field(&rho_i, &mut cache_i),
                                )
                            },
                            || eval_field(&rho_d, &mut cache_d),
                        )
                    } else {
                        (
                            (
                                eval_field(&rho_e, &mut cache_e),
                                eval_field(&rho_i, &mut cache_i),
                            ),
                            eval_field(&rho_d, &mut cache_d),
                        )
                    };
                    let (u_e, g_e, _) = res_e?;
                    let (u_i, g_i, u_vec_i) = res_i?;
                    let (u_d, g_d, _) = res_d?;

                    // Minimize robust average u_out (< 0 means jaw clamps shut onto workpiece).
                    let u_comb = 0.4 * u_e + 0.4 * u_i + 0.2 * u_d;
                    if it == 0 {
                        u_scale = u_i.abs().max(1e-9);
                    }
                    rho_phys_active = apply_passive_density(&rho_i, &passive_active);
                    let rho_d_eff = apply_passive_density(&rho_d, &passive_active);
                    last_u_out = u_i;
                    last_vf_dil = rho_d_eff.iter().sum::<f64>() / n_active as f64;
                    last_u_vec = u_vec_i;
                    if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                        let (_, _, mag_half) = mm.cell_disp_fields_mm(&last_u_vec);
                        raw_morphs.push((
                            it,
                            u_i,
                            mm.scatter_active_to_grid(&rho_phys_active, 0.0),
                            Some(("disp_mag_mm".into(), mag_half)),
                            BTreeMap::from([
                                ("output_displacement_m".into(), last_u_out),
                                ("dilated_volume_fraction".into(), last_vf_dil),
                            ]),
                        ));
                    }

                    let df_e: Vec<f64> = g_e.into_iter().map(|v| 0.4 * v / u_scale).collect();
                    let df_i: Vec<f64> = g_i.into_iter().map(|v| 0.4 * v / u_scale).collect();
                    let df_d: Vec<f64> = g_d.into_iter().map(|v| 0.2 * v / u_scale).collect();
                    let df0_dx = cone.backward(&triplet.backward(beta, &x_tilde, &df_e, &df_i, &df_d));

                    let g0 = last_vf_dil / vol_frac - 1.0;
                    let dg0_dx =
                        cone.backward(&triplet.backward(beta, &x_tilde, &zeros, &zeros, &dg0_d));

                    Ok(CustomMmaStep {
                        mma_obj: u_comb / u_scale,
                        record_obj: u_i,
                        grad_x: df0_dx,
                        constraints: vec![g0],
                        constraint_grads_x: vec![dg0_dx],
                    })
                }
            },
        )?;
        obj_hist = hist;
        let con_name = if is_nominal_gripper {
            "volume_fraction"
        } else {
            "dilated_volume_fraction"
        };
        constraints_final.push(ConstraintMargin::le(con_name, last_vf_dil, vol_frac, "-"));
        extra_metrics.insert("output_displacement_m".into(), last_u_out);
        extra_metrics.insert("dilated_volume_fraction".into(), last_vf_dil);
        extra_metrics.insert(
            "volume_fraction".into(),
            rho_phys_active.iter().sum::<f64>() / n_active as f64,
        );

        let (ux_half, uy_half, mag_half) = mm.cell_disp_fields_mm(&last_u_vec);
        let ux_full = mirror_y_col_major(nx, ny, &ux_half, false);
        let uy_full = mirror_y_col_major(nx, ny, &uy_half, true);
        let mag_full = mirror_y_col_major(nx, ny, &mag_half, false);
        let ny_full = 2 * ny;
        secondary_fields.push((
            "2D displacement magnitude".into(),
            "mm".into(),
            "disp_mag_mm".into(),
            col_to_row_major(nx, ny_full, &mag_full),
        ));
        secondary_fields.push((
            "2D displacement ux".into(),
            "mm".into(),
            "disp_ux_mm".into(),
            col_to_row_major(nx, ny_full, &ux_full),
        ));
        secondary_fields.push((
            "2D displacement uy".into(),
            "mm".into(),
            "disp_uy_mm".into(),
            col_to_row_major(nx, ny_full, &uy_full),
        ));
    } else if is_modal {
        obj_label = "fundamental_freq_hz";
        obj_unit = "Hz";
        let e0 = ext_opt
            .as_ref()
            .map(|e| e.e0)
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(70.0e9);
        let nu = ext_opt
            .as_ref()
            .map(|e| e.nu)
            .filter(|&v| v.is_finite() && v > 0.0 && v < 0.499)
            .unwrap_or(0.33);
        let rho0 = ext_opt
            .as_ref()
            .map(|e| e.rho)
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(2700.0);
        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, rho = {:.0} kg/m^3, t = {:.1} mm)",
                ext.part_name,
                e0 * 1e-9,
                nu,
                rho0,
                thickness * 1e3,
            ));
        }
        let ws = SolidFemWorkspace::new(&mm.mesh, nu, PlaneKind::Stress, thickness, 0.0)?;
        let stiff = StiffnessInterpolation::Ramp {
            q: 8.0,
            e0,
            e_min: 1e-6 * e0,
        };
        let mass = MassInterpolation::Pedersen {
            p_low: 6.0,
            threshold: 0.1,
            rho0,
            rho_min: 1e-6 * rho0,
        };
        let (fixed, _) = build_struct_bcs(&ws, 0.0, 0.0);
        let tip_node = mm
            .node_at(nx, ny / 2)
            .unwrap_or_else(|| mm.mesh.nodes.len().saturating_sub(1));
        let tip_mass = 0.25 * rho0 * lx * ly * thickness;
        let extra_masses = [(tip_node, tip_mass)];

        annotations.push(TopOptAnnotation2D::FixedEdge {
            a: [bbox.0[0], bbox.0[1]],
            b: [bbox.0[0], bbox.1[1]],
            label: "Clamped Root".into(),
        });
        annotations.push(TopOptAnnotation2D::PinHole {
            center: [bbox.1[0], 0.5 * (bbox.0[1] + bbox.1[1])],
            radius: 0.07 * ly,
            keep_in_radius: None,
            label: "Tip Mass".into(),
        });

        let mut cfg = DensityMmaConfig::direct(max_iter, 1, 0.15);
        cfg.beta_schedule = Some(sharp_beta_schedule(max_iter));
        cfg.reset_on_beta_jump = true;
        cfg.progress_label = Some("Modal eigenfrequency MMA iteration".into());
        let filter = DensityFilter::Cone(cone);
        let mut lam_scale = 1.0_f64;
        let mut last_f1 = 0.0_f64;
        let mut last_f2 = 0.0_f64;
        let mut last_mode1_col = vec![0.0_f64; n_grid];
        let dg0_dcell: Vec<f64> = passive_active
            .iter()
            .map(|p| {
                if p.is_some() {
                    0.0
                } else {
                    1.0 / (n_active as f64 * vol_frac)
                }
            })
            .collect();

        let out = run_density_mma(
            &cfg,
            &filter,
            &x0,
            Some(cancel),
            progress,
            |_| false,
            |_| true,
            |it, rho_bar, _| {
                let rho_eff = apply_passive_density(rho_bar, &passive_active);
                let rho_tri = expand_cells_to_tris(&rho_eff);
                let mres = eval_modal_unstructured(
                    &ws,
                    &rho_tri,
                    stiff,
                    mass,
                    true,
                    &extra_masses,
                    &fixed,
                    None,
                    2,
                    8.0,
                    1e-6,
                    200,
                )?;
                if it == 0 {
                    lam_scale = mres.ks_omega2.abs().max(1.0);
                }
                last_f1 = mres.freqs_hz.first().copied().unwrap_or(0.0);
                last_f2 = mres.freqs_hz.get(1).copied().unwrap_or(0.0);
                if let Some(phi1) = mres.mode_shapes.first() {
                    last_mode1_col = mm.cell_mode_mag(phi1);
                }
                let vf_cur = rho_eff.iter().sum::<f64>() / n_active as f64;
                if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                    raw_morphs.push((
                        it,
                        last_f1,
                        mm.scatter_active_to_grid(&rho_eff, 0.0),
                        Some(("mode1_disp".into(), last_mode1_col.clone())),
                        BTreeMap::from([
                            ("f1_hz".into(), last_f1),
                            ("f2_hz".into(), last_f2),
                            ("volume_fraction".into(), vf_cur),
                        ]),
                    ));
                }

                // Maximize ks_omega2 -> minimize -ks_omega2 / lam_scale
                let f0 = -mres.ks_omega2 / lam_scale;
                let mut df0_dcell: Vec<f64> = reduce_tris_to_cells(&mres.d_ks_omega2_d_rho)
                    .into_iter()
                    .map(|v| -v / lam_scale)
                    .collect();
                mask_passive_grad(&mut df0_dcell, &passive_active);
                let g0 = vf_cur / vol_frac - 1.0;

                Ok(DensityMmaEval {
                    mma_obj: f0,
                    record_obj: last_f1,
                    grad_rho_bar: df0_dcell,
                    constraints: vec![g0],
                    constraint_grads_rho_bar: vec![dg0_dcell.clone()],
                })
            },
        )?;
        rho_phys_active = apply_passive_density(&out.rho_bar, &passive_active);
        obj_hist = out.history;
        let vf_end = rho_phys_active.iter().sum::<f64>() / n_active as f64;
        constraints_final.push(ConstraintMargin::le("volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("f1_hz".into(), last_f1);
        extra_metrics.insert("f2_hz".into(), last_f2);
        extra_metrics.insert("volume_fraction".into(), vf_end);
        secondary_fields.push((
            "2D mode-1 eigenmode".into(),
            "-".into(),
            "mode1_disp".into(),
            col_to_row_major(nx, ny, &last_mode1_col),
        ));
    } else {
        // Thermal Heat Spreader 2D: solve for temperature rise dT = T - T_sink (Dirichlet dT = 0)
        // so thermal_compliance = q^T (T - T_sink) measures pure conductive thermal resistance
        // without the constant Q * T_sink offset; add +T_sink when reporting absolute temperatures.
        let t_sink_k = ext_opt
            .as_ref()
            .and_then(|e| {
                e.thermal_bcs
                    .iter()
                    .find(|tb| tb.kind == "temperature_bc" && tb.value.is_finite() && tb.value > 0.0)
                    .map(|tb| tb.value)
            })
            .unwrap_or(300.0);
        let k0 = ext_opt
            .as_ref()
            .map(|e| e.k_solid)
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(200.0);
        let k_min = (1e-3 * k0).max(1e-4);
        let q_vol_w_m3 = ext_opt
            .as_ref()
            .and_then(|e| {
                e.thermal_bcs
                    .iter()
                    .find(|tb| tb.kind == "heat_source" && tb.value.is_finite() && tb.value > 0.0)
                    .map(|tb| tb.value)
                    .or_else(|| {
                        e.thermal_bcs
                            .iter()
                            .find(|tb| {
                                tb.kind == "heat_flux_bc" && tb.value.is_finite() && tb.value > 0.0
                            })
                            .map(|tb| tb.value / thickness)
                    })
            })
            .unwrap_or(2.0e5);
        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (k = {:.1} W/(m*K), T_sink = {:.1} K, q''' = {:.3e} W/m^3, t = {:.1} mm)",
                ext.part_name,
                k0,
                t_sink_k,
                q_vol_w_m3,
                thickness * 1e3,
            ));
        }
        obj_label = "thermal_compliance";
        obj_unit = "W*K";
        let ws = SolidFemWorkspace::new(&mm.mesh, 0.30, PlaneKind::Stress, thickness, 0.0)?;
        let cond = ConductivityInterpolation::Simp {
            p: 3.0,
            k0,
            k_min,
        };
        let mut fixed_temps = Vec::new();
        for gy in 0..=ny {
            let y = bbox.0[1] + gy as f64 * dy;
            if y >= bbox.0[1] + 0.4 * ly
                && y <= bbox.0[1] + 0.6 * ly
                && let Some(n) = mm.node_at(0, gy)
            {
                fixed_temps.push((n, 0.0));
            }
        }
        if fixed_temps.is_empty()
            && let Some(n) = mm.node_at(0, ny / 2)
        {
            fixed_temps.push((n, 0.0));
        }
        let nodal_q = vec![0.0; ws.n_nodes];
        let elem_q = vec![(q_vol_w_m3, 0.0_f64); ws.n_elems];

        annotations.push(TopOptAnnotation2D::PortZone {
            min: [bbox.0[0], bbox.0[1] + 0.4 * ly],
            max: [bbox.0[0] + 0.04 * lx, bbox.0[1] + 0.6 * ly],
            label: format!("Heat Sink ({t_sink_k:.0} K)"),
            color: [56, 189, 248, 190],
        });
        annotations.push(TopOptAnnotation2D::PortZone {
            min: bbox.0,
            max: bbox.1,
            label: "Uniform Heat Load".into(),
            color: [239, 68, 68, 45],
        });

        let mut cfg = DensityMmaConfig::direct(max_iter, 1, 0.20);
        cfg.beta_schedule = Some(sharp_beta_schedule(max_iter));
        cfg.reset_on_beta_jump = true;
        cfg.progress_label = Some("Thermal heat spreader MMA iteration".into());
        let filter = DensityFilter::Cone(cone);
        let mut ct_scale = 1.0_f64;
        let mut last_tmax = t_sink_k;
        let mut last_temp_grid = vec![t_sink_k; n_grid];
        let dg0_dcell: Vec<f64> = passive_active
            .iter()
            .map(|p| {
                if p.is_some() {
                    0.0
                } else {
                    1.0 / (n_active as f64 * vol_frac)
                }
            })
            .collect();

        let out = run_density_mma(
            &cfg,
            &filter,
            &x0,
            Some(cancel),
            progress,
            |_| false,
            |_| true,
            |it, rho_bar, _| {
                let rho_eff = apply_passive_density(rho_bar, &passive_active);
                let rho_tri = expand_cells_to_tris(&rho_eff);
                let tres = eval_thermal_conduction_unstructured(
                    &ws,
                    &rho_tri,
                    cond,
                    &nodal_q,
                    Some(&elem_q),
                    &[],
                    &fixed_temps,
                    12.0,
                    20.0,
                    &solver_opts,
                    &mut cache,
                )?;
                if it == 0 {
                    ct_scale = tres.thermal_compliance.abs().max(1e-12);
                }
                last_tmax = t_sink_k + tres.max_temp_k;
                last_temp_grid.fill(t_sink_k);
                for &(ix, iy) in &mm.active_coords {
                    let corners = [
                        mm.node_at(ix, iy),
                        mm.node_at(ix + 1, iy),
                        mm.node_at(ix + 1, iy + 1),
                        mm.node_at(ix, iy + 1),
                    ];
                    let mut st = 0.0;
                    let mut cnt = 0.0;
                    for n_opt in corners {
                        if let Some(n) = n_opt
                            && n < tres.temperatures.len()
                        {
                            st += tres.temperatures[n];
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        last_temp_grid[ix * ny + iy] = t_sink_k + st / cnt;
                    }
                }
                let vf_cur = rho_eff.iter().sum::<f64>() / n_active as f64;
                if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                    raw_morphs.push((
                        it,
                        tres.thermal_compliance,
                        mm.scatter_active_to_grid(&rho_eff, 0.0),
                        Some(("temperature_k".into(), last_temp_grid.clone())),
                        BTreeMap::from([
                            ("max_temp_k".into(), last_tmax),
                            ("volume_fraction".into(), vf_cur),
                        ]),
                    ));
                }

                let f0 = tres.thermal_compliance / ct_scale;
                let mut df0_dcell: Vec<f64> = reduce_tris_to_cells(&tres.d_compliance_d_rho)
                    .into_iter()
                    .map(|v| v / ct_scale)
                    .collect();
                mask_passive_grad(&mut df0_dcell, &passive_active);
                let g0 = vf_cur / vol_frac - 1.0;

                Ok(DensityMmaEval {
                    mma_obj: f0,
                    record_obj: tres.thermal_compliance,
                    grad_rho_bar: df0_dcell,
                    constraints: vec![g0],
                    constraint_grads_rho_bar: vec![dg0_dcell.clone()],
                })
            },
        )?;
        rho_phys_active = apply_passive_density(&out.rho_bar, &passive_active);
        obj_hist = out.history;
        let vf_end = rho_phys_active.iter().sum::<f64>() / n_active as f64;
        constraints_final.push(ConstraintMargin::le("volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("max_temp_k".into(), last_tmax);
        extra_metrics.insert("volume_fraction".into(), vf_end);
        secondary_fields.push((
            "2D temperature field".into(),
            "K".into(),
            "temperature_k".into(),
            col_to_row_major(nx, ny, &last_temp_grid),
        ));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let init_obj = obj_hist.first().copied().unwrap_or(0.0);
    let final_obj = obj_hist.last().copied().unwrap_or(0.0);
    let max_viol = constraints_final
        .iter()
        .map(|c| c.violation)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_viol = if max_viol.is_finite() { max_viol } else { 0.0 };
    let feasible = constraints_final.iter().all(ConstraintMargin::is_feasible);

    let iters: Vec<f64> = (1..=obj_hist.len()).map(|i| i as f64).collect();
    push_curve(
        res,
        comp,
        obj_label,
        "iteration",
        "-",
        obj_unit,
        iters,
        obj_hist.clone(),
    );

    push_metric(res, comp, "initial_objective", init_obj, obj_unit);
    push_metric(res, comp, "final_objective", final_obj, obj_unit);
    push_metric(res, comp, "max_constraint_violation", max_viol, "-");
    push_metric(res, comp, "constraints_satisfied", if feasible { 1.0 } else { 0.0 }, "-");
    push_metric(res, comp, "iterations", obj_hist.len() as f64, "-");
    for (k, &v) in &extra_metrics {
        let u = if k.ends_with("_mpa") {
            "MPa"
        } else if k.ends_with("_hz") {
            "Hz"
        } else if k.ends_with("_k") {
            "K"
        } else if k.ends_with("_m") {
            "m"
        } else {
            "-"
        };
        push_metric(res, comp, k.clone(), v, u);
    }
    push_scalar_channel(res, comp, "final_objective", obj_unit, final_obj);
    push_scalar_channel(res, comp, "max_constraint_violation", "-", max_viol);

    // Mirror half-symmetry compliant gripper across y = 0 for all snapshots, fields, and 3D extrusion.
    let (disp_bbox, disp_nx, disp_ny) = if is_compliant {
        (([bbox.0[0], -ly], [bbox.1[0], ly]), nx, 2 * ny)
    } else {
        (bbox, nx, ny)
    };
    let make_display_snap = |rho_col_raw: &[f64],
                             ov_opt: Option<&(String, Vec<f64>)>,
                             summary: BTreeMap<String, f64>|
     -> TopologySnapshot {
        let rho_col = if is_compliant {
            mirror_y_col_major(nx, ny, rho_col_raw, false)
        } else {
            rho_col_raw.to_vec()
        };
        let mut overlay_fields = BTreeMap::new();
        if let Some((ov_key, ov_col_raw)) = ov_opt
            && ov_col_raw.len() == n_grid
        {
            let ov_col = if is_compliant {
                mirror_y_col_major(nx, ny, ov_col_raw, ov_key.contains("uy"))
            } else {
                ov_col_raw.clone()
            };
            overlay_fields.insert(ov_key.clone(), col_to_row_major(disp_nx, disp_ny, &ov_col));
        }
        TopologySnapshot {
            bbox_2d: disp_bbox,
            grid_nx: disp_nx,
            grid_ny: disp_ny,
            primary_field: col_to_row_major(disp_nx, disp_ny, &rho_col),
            primary_label: "physical_density".into(),
            overlay_fields,
            contours: extract_density_contours_2d(
                disp_bbox,
                disp_nx,
                disp_ny,
                &rho_col,
                0.5,
                region_name,
            ),
            summary_metrics: summary,
            annotations_2d: annotations.clone(),
            cad_assembly_id: cad_assembly_id.clone(),
            ..Default::default()
        }
    };

    // Downsample captured intermediate morphs to up to 9 pre-final frames (+ final = 10 frames).
    let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
    const MAX_PRE_FRAMES: usize = 9;
    let final_iter_id = obj_hist.len().max(1);
    if !raw_morphs.is_empty() {
        let n_raw = raw_morphs.len();
        let chosen_indices: Vec<usize> = if n_raw <= MAX_PRE_FRAMES {
            (0..n_raw).collect()
        } else {
            (0..MAX_PRE_FRAMES)
                .map(|k| (k * (n_raw - 1)) / MAX_PRE_FRAMES.max(1))
                .collect()
        };
        for idx in chosen_indices {
            let (it_id, obj_val, ref rho_col_raw, ref ov_opt, ref sum_map) = raw_morphs[idx];
            if it_id == final_iter_id {
                continue;
            }
            if morph_steps.last().is_none_or(|(id, _, _)| *id != it_id) {
                morph_steps.push((
                    it_id,
                    obj_val,
                    make_display_snap(rho_col_raw, ov_opt.as_ref(), sum_map.clone()),
                ));
            }
        }
    }

    let final_rho_grid = mm.scatter_active_to_grid(&rho_phys_active, 0.0);
    let final_rho_disp = if is_compliant {
        mirror_y_col_major(nx, ny, &final_rho_grid, false)
    } else {
        final_rho_grid
    };
    let rho_rm = col_to_row_major(disp_nx, disp_ny, &final_rho_disp);
    let contours_final = extract_density_contours_2d(
        disp_bbox,
        disp_nx,
        disp_ny,
        &final_rho_disp,
        0.5,
        region_name,
    );
    let mut overlays = BTreeMap::new();
    for (sec_name, sec_unit, ov_key, sec_rm) in secondary_fields {
        if let Some(f_sec) = grid_row_major_to_field(
            comp,
            sec_name,
            sec_unit,
            disp_bbox,
            disp_nx,
            disp_ny,
            &sec_rm,
            vec![],
        ) {
            res.fields.push(f_sec);
        }
        overlays.insert(ov_key, sec_rm);
    }

    let mut snap = TopologySnapshot {
        bbox_2d: disp_bbox,
        grid_nx: disp_nx,
        grid_ny: disp_ny,
        primary_field: rho_rm,
        primary_label: "physical_density".into(),
        overlay_fields: overlays,
        contours: contours_final,
        summary_metrics: extra_metrics.clone(),
        annotations_2d: annotations,
        cad_assembly_id,
        ..Default::default()
    };

    let (extrude_color, extrude_ov): ([u8; 4], Option<(&str, &str)>) = if is_stress {
        ([168, 178, 192, 245], Some(("von_mises_mpa", "MPa")))
    } else if is_am {
        ([176, 184, 196, 245], Some(("disp_mag_mm", "mm")))
    } else if is_compliant {
        ([120, 152, 210, 245], Some(("disp_mag_mm", "mm")))
    } else if is_modal {
        ([186, 194, 204, 245], Some(("mode1_disp", "-")))
    } else {
        ([204, 126, 78, 245], Some(("temperature_k", "K")))
    };
    attach_extruded_3d_preview(
        &mut snap,
        thickness,
        extrude_color,
        &prob_str,
        extrude_ov,
        res,
        p.comp.id,
    );

    if let Some(f_rho) = snapshot_to_field(comp, "2D density field", "-", &snap, false) {
        res.fields.push(f_rho);
    }

    if morph_steps.last().is_some_and(|(id, _, _)| *id == final_iter_id) {
        morph_steps.pop();
    }
    morph_steps.push((final_iter_id, final_obj, snap));

    let minimize_obj = !is_modal;
    res.topopt = Some(build_continuum_study_result(
        prob_str.clone(),
        obj_label,
        obj_unit,
        minimize_obj,
        &obj_hist,
        constraints_final,
        extra_metrics,
        morph_steps,
        elapsed_ms,
    ));

    log(&format!(
        "{comp}: {prob_str} ({nx}x{ny}, Vf={vol_frac:.2}): {obj_label} {init_obj:.4e} -> {final_obj:.4e} {obj_unit}, max_viol={max_viol:+.4e}, {} iters",
        obj_hist.len()
    ));
    Ok(())
}

// ------------------------------------------------------------------------------------ 5. topopt_wave

fn run_topopt_wave(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let t0 = Instant::now();
    let comp = p.comp.name.as_str();
    let prob_str = p_choice(p, "problem");
    let nx = p_int(p, "nx")?.clamp(12, 120) as usize;
    let ny = p_int(p, "ny")?.clamp(6, 80) as usize;
    let vol_frac = p_num(p, "vol_frac")?.clamp(0.05, 0.98);
    let max_iter = p_int(p, "max_iter")?.clamp(2, 200) as usize;

    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
    }
    if let Some(cb) = progress {
        cb(0.10, "Running complex-Helmholtz UPML wave inverse design");
    }

    let ext_wave = extract_wave_from_map(p.project, p.case, p.comp);

    if prob_str.starts_with("RF ") {
        let is_bend = prob_str.contains("Dielectric Bend");
        let mut prob = if prob_str.contains("Mode Converter") {
            RfTopOptProblem::wr90_mode_converter(&[15.0e9], 1, 2)
        } else if is_bend {
            let f_1550nm = 299_792_458.0 / 1.55e-6;
            RfTopOptProblem::dielectric_bend_90(&[f_1550nm], 12.0)
        } else {
            RfTopOptProblem::wr90_bandpass_filter(&[10.0e9], &[8.2e9, 11.5e9])
        };

        if let Some(ref rf) = ext_wave.rf {
            if is_bend {
                if rf.width_a.is_finite() && rf.width_a > 0.0 && rf.width_a <= 1e-3 {
                    prob.width = rf.width_a;
                    if rf.length_l.is_finite() && rf.length_l > 0.0 && rf.length_l <= 1e-3 {
                        prob.length = rf.length_l;
                    }
                    if rf.eps_r.is_finite() && rf.eps_r > 1.05 {
                        prob.eps_solid = rf.eps_r;
                        for reg in &mut prob.fixed_regions {
                            reg.eps_r = rf.eps_r;
                        }
                    }
                }
            } else {
                if rf.width_a.is_finite() && rf.width_a > 1e-6 {
                    prob.width = rf.width_a;
                }
                if rf.length_l.is_finite() && rf.length_l > 1e-6 {
                    prob.length = rf.length_l;
                }
                if rf.eps_r.is_finite() && rf.eps_r > 1.05 {
                    prob.eps_solid = rf.eps_r;
                }
            }
            log(&format!(
                "{comp}: connected RF waveguide '{}' (a = {:.3e} m, L = {:.3e} m, eps_r = {:.2}, mode = {}, pol = {})",
                rf.name,
                prob.width,
                prob.length,
                prob.eps_solid,
                rf.mode,
                rf.polarization,
            ));
        }

        if is_bend {
            let n_sq = nx.min(ny.max(16)).clamp(14, 48);
            prob.nx_phys = n_sq;
            prob.ny_phys = n_sq;
        } else {
            prob.nx_phys = nx;
            prob.ny_phys = ny;
            let dx = prob.length / nx as f64;
            let p1 = 3usize;
            let p2 = 3usize;
            prob.port1_offset_cells = p1;
            prob.port2_offset_cells = p2;
            let x0 = (4.0 * dx).max(0.20 * prob.length).min(0.40 * prob.length);
            let x1 = ((nx - 4) as f64 * dx)
                .min(0.80 * prob.length)
                .max(0.60 * prob.length);
            prob.design_box = [x0, x1, 0.0, prob.width];
        }
        let dx = prob.length / prob.nx_phys as f64;
        prob.opt.max_iter = max_iter;
        prob.opt.max_vol_frac = Some(vol_frac);
        prob.opt.init_rho = (0.85 * vol_frac).clamp(0.15, 0.85);
        prob.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx };
        let wave_beta_max = if max_iter >= 35 { 24.0 } else { 16.0 };
        prob.opt.beta_schedule = BetaSchedule {
            beta_init: 1.0,
            beta_max: wave_beta_max,
            factor: 2.0,
            step_iters: (max_iter / 4).max(4),
            start_iter: (max_iter / 5).max(3),
        };

        let sol = solve_rf_topopt(&prob)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let fallback_eval;
        let (init_samples, init_obj) = if !sol.initial_samples.is_empty() {
            (
                sol.initial_samples.as_slice(),
                sol.objective_history
                    .first()
                    .copied()
                    .unwrap_or(sol.objective),
            )
        } else {
            let mut cache = SparseComplexCache::new();
            let rho_init = vec![prob.opt.init_rho; sol.physical_rho.len()];
            fallback_eval = eval_rf_objective(&prob, &rho_init, false, &mut cache)?;
            (fallback_eval.samples.as_slice(), fallback_eval.objective)
        };

        let init_s21_sq = init_samples.first().map(|s| s.s21_sq).unwrap_or(0.0);
        let init_s11_sq = init_samples.first().map(|s| s.s11_sq).unwrap_or(0.0);
        let final_s21_sq = sol.samples.first().map(|s| s.s21_sq).unwrap_or(0.0);
        let final_s11_sq = sol.samples.first().map(|s| s.s11_sq).unwrap_or(0.0);

        let iters: Vec<f64> = (1..=sol.objective_history.len()).map(|i| i as f64).collect();
        push_curve(
            res,
            comp,
            "RF inverse-design objective",
            "iteration",
            "-",
            "-",
            iters,
            sol.objective_history.clone(),
        );

        push_metric(res, comp, "initial_s21_sq", init_s21_sq, "-");
        push_metric(res, comp, "final_s21_sq", final_s21_sq, "-");
        push_metric(res, comp, "initial_s11_sq", init_s11_sq, "-");
        push_metric(res, comp, "final_s11_sq", final_s11_sq, "-");
        push_metric(res, comp, "initial_objective", init_obj, "-");
        push_metric(res, comp, "final_objective", sol.objective, "-");
        push_metric(res, comp, "volume_fraction", sol.volume_fraction, "-");
        push_metric(res, comp, "iterations", sol.iterations as f64, "-");

        push_scalar_channel(res, comp, "final_s21_sq", "-", final_s21_sq);
        push_scalar_channel(res, comp, "final_s11_sq", "-", final_s11_sq);
        push_scalar_channel(res, comp, "final_objective", "-", sol.objective);

        // Reconstruct physical 2D relative permittivity grids (row-major: iy * nx_phys + ix).
        let nx_p = prob.nx_phys;
        let ny_p = prob.ny_phys;
        let mut base_eps = vec![prob.eps_void; nx_p * ny_p];
        let dy = prob.width / ny_p as f64;
        for iy in 0..ny_p {
            let yc = (iy as f64 + 0.5) * dy;
            for ix in 0..nx_p {
                let xc = (ix as f64 + 0.5) * dx;
                for reg in &prob.fixed_regions {
                    if xc >= reg.x_min && xc <= reg.x_max && yc >= reg.y_min && yc <= reg.y_max {
                        base_eps[iy * nx_p + ix] = reg.eps_r;
                    }
                }
            }
        }
        let build_rf_eps_grid = |rho_vec: &[f64]| -> Vec<f64> {
            let mut g = base_eps.clone();
            for (&(ix_tot, iy_tot), &rho) in sol.design_elem_indices.iter().zip(rho_vec) {
                if ix_tot >= prob.pml_x_cells && iy_tot >= prob.pml_y_cells {
                    let ix = ix_tot - prob.pml_x_cells;
                    let iy = iy_tot - prob.pml_y_cells;
                    if ix < nx_p && iy < ny_p {
                        g[iy * nx_p + ix] = prob.eps_void + rho * (prob.eps_solid - prob.eps_void);
                    }
                }
            }
            g
        };

        let eps_grid = build_rf_eps_grid(&sol.physical_rho);
        let bbox = ([0.0, 0.0], [prob.length, prob.width]);
        let iso_eps = 0.5 * (prob.eps_void + prob.eps_solid);
        let final_eps_col = row_to_col_major(nx_p, ny_p, &eps_grid);
        let final_contours = extract_density_contours_2d(
            bbox,
            nx_p,
            ny_p,
            &final_eps_col,
            iso_eps,
            "dielectric_structure",
        );

        let mut overlays = BTreeMap::new();
        let mid_sample = sol.samples.get(sol.samples.len() / 2);
        let (emag_opt, re_ez_opt) = if let Some(ms) = mid_sample
            && ms.mag_field.len() == nx_p * ny_p
            && ms.re_field.len() == nx_p * ny_p
        {
            (Some(ms.mag_field.clone()), Some(ms.re_field.clone()))
        } else {
            let nny_tot = sol.ny_total + 1;
            if !sol.field.is_empty() && sol.field.len() == (sol.nx_total + 1) * nny_tot {
                let mut emag = vec![0.0_f64; nx_p * ny_p];
                let mut re_ez = vec![0.0_f64; nx_p * ny_p];
                for px in 0..nx_p {
                    let ix = px + prob.pml_x_cells;
                    for py in 0..ny_p {
                        let iy = py + prob.pml_y_cells;
                        if ix < sol.nx_total && iy < sol.ny_total {
                            let n00 = ix * nny_tot + iy;
                            let n10 = (ix + 1) * nny_tot + iy;
                            let n11 = (ix + 1) * nny_tot + (iy + 1);
                            let n01 = ix * nny_tot + (iy + 1);
                            emag[py * nx_p + px] = 0.25
                                * (sol.field[n00].norm()
                                    + sol.field[n10].norm()
                                    + sol.field[n11].norm()
                                    + sol.field[n01].norm());
                            re_ez[py * nx_p + px] = 0.25
                                * (sol.field[n00].re
                                    + sol.field[n10].re
                                    + sol.field[n11].re
                                    + sol.field[n01].re);
                        }
                    }
                }
                (Some(emag), Some(re_ez))
            } else {
                (None, None)
            }
        };
        if let Some(emag) = emag_opt {
            overlays.insert("field_mag".into(), emag);
        }
        if let Some(re_ez) = re_ez_opt {
            if let Some(f_re) = grid_row_major_to_field(
                comp,
                "2D Re(E_z) propagating wave",
                "V/m",
                bbox,
                nx_p,
                ny_p,
                &re_ez,
                vec![],
            ) {
                res.fields.push(f_re);
            }
            overlays.insert("re_ez".into(), re_ez);
        }

        let rf_ann = rf_wave_annotations(&prob);
        let mut snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx_p,
            grid_ny: ny_p,
            primary_field: eps_grid,
            primary_label: "eps_r".into(),
            overlay_fields: overlays,
            contours: final_contours,
            summary_metrics: BTreeMap::from([
                ("final_s21_sq".into(), final_s21_sq),
                ("final_s11_sq".into(), final_s11_sq),
                ("volume_fraction".into(), sol.volume_fraction),
            ]),
            annotations_2d: rf_ann.clone(),
            ..Default::default()
        };
        // WR-90 narrow-wall height b = 10.16 mm; proportional slab thickness for photonic bends.
        let rf_extrude_t = if prob_str.contains("Dielectric Bend") {
            0.25 * prob.width
        } else {
            0.01016
        };
        attach_extruded_3d_preview(
            &mut snap,
            rf_extrude_t,
            [214, 158, 72, 240],
            &prob_str,
            Some(("field_mag", "V/m")),
            res,
            p.comp.id,
        );
        if let Some(f_eps) = snapshot_to_field(
            comp,
            "2D relative permittivity eps_r",
            "-",
            &snap,
            false,
        ) {
            res.fields.push(f_eps);
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
        let n_m = sol.morph_snapshots.len();
        for (idx, (it_id, obj_val, rho_vec)) in sol.morph_snapshots.iter().enumerate() {
            if idx + 1 == n_m {
                break;
            }
            let eg = build_rf_eps_grid(rho_vec);
            let eg_col = row_to_col_major(nx_p, ny_p, &eg);
            let vf_m = rho_vec.iter().sum::<f64>() / rho_vec.len().max(1) as f64;
            let m_snap = TopologySnapshot {
                bbox_2d: bbox,
                grid_nx: nx_p,
                grid_ny: ny_p,
                primary_field: eg,
                primary_label: "eps_r".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(
                    bbox,
                    nx_p,
                    ny_p,
                    &eg_col,
                    iso_eps,
                    "dielectric_structure",
                ),
                summary_metrics: BTreeMap::from([("volume_fraction".into(), vf_m)]),
                annotations_2d: rf_ann.clone(),
                ..Default::default()
            };
            morph_steps.push((*it_id, *obj_val, m_snap));
        }
        if morph_steps.is_empty() {
            let init_rho = vec![prob.opt.init_rho; sol.physical_rho.len()];
            let eg = build_rf_eps_grid(&init_rho);
            let eg_col = row_to_col_major(nx_p, ny_p, &eg);
            let init_snap = TopologySnapshot {
                bbox_2d: bbox,
                grid_nx: nx_p,
                grid_ny: ny_p,
                primary_field: eg,
                primary_label: "eps_r".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(
                    bbox,
                    nx_p,
                    ny_p,
                    &eg_col,
                    iso_eps,
                    "dielectric_structure",
                ),
                summary_metrics: BTreeMap::from([
                    ("final_s21_sq".into(), init_s21_sq),
                    ("final_s11_sq".into(), init_s11_sq),
                    ("volume_fraction".into(), prob.opt.init_rho),
                ]),
                annotations_2d: rf_ann,
                ..Default::default()
            };
            morph_steps.push((0usize, init_obj, init_snap));
        }
        morph_steps.push((sol.iterations.max(1), sol.objective, snap));
        res.topopt = Some(build_continuum_study_result(
            prob_str.clone(),
            "rf_objective",
            "-",
            true,
            &sol.objective_history,
            vec![ConstraintMargin::le(
                "volume_fraction",
                sol.volume_fraction,
                vol_frac + 1e-3,
                "-",
            )],
            BTreeMap::from([
                ("final_s21_sq".into(), final_s21_sq),
                ("final_s11_sq".into(), final_s11_sq),
            ]),
            morph_steps,
            elapsed_ms,
        ));

        log(&format!(
            "{comp}: {prob_str} ({nx_p}x{ny_p}, Vf={vol_frac:.2}): |S21|^2 {init_s21_sq:.3} -> {final_s21_sq:.3}, |S11|^2 {init_s11_sq:.3} -> {final_s11_sq:.3}, {} iters",
            sol.iterations
        ));
    } else {
        // Acoustic inverse design (Reactive Muffler 2D or Sound Barrier 2D)
        let is_barrier = prob_str.contains("Barrier");
        let mut prob = if is_barrier {
            AcousticTopOptProblem::sound_barrier_2d(&[450.0], vol_frac)
        } else {
            AcousticTopOptProblem::duct_muffler_2d(&[600.0], vol_frac)
        };
        if let Some(ref ac) = ext_wave.acoustic {
            if ac.c_air.is_finite() && ac.c_air > 10.0 {
                prob.c_air = ac.c_air;
            }
            if ac.rho_air.is_finite() && ac.rho_air > 0.01 {
                prob.rho_air = ac.rho_air;
            }
            if !is_barrier {
                if let Some(l) = ac.length
                    && l.is_finite()
                    && (0.05..=20.0).contains(&l)
                {
                    prob.length = l;
                }
                if let Some(h) = ac.height
                    && h.is_finite()
                    && (0.05..=20.0).contains(&h)
                {
                    prob.height = h;
                }
            } else if let (Some(l), Some(h)) = (ac.length, ac.height)
                && l.is_finite()
                && h.is_finite()
                && (0.5..=20.0).contains(&l)
                && (0.5..=20.0).contains(&h)
            {
                let sx = l / prob.length;
                let sy = h / prob.height;
                prob.length = l;
                prob.height = h;
                if let AcousticBoundaryConfig::HalfSpaceBarrier {
                    ref mut source_xy,
                    ref mut listener_box,
                    ..
                } = prob.boundary
                {
                    source_xy[0] *= sx;
                    source_xy[1] *= sy;
                    listener_box[0] *= sx;
                    listener_box[1] *= sx;
                    listener_box[2] *= sy;
                    listener_box[3] *= sy;
                }
                for bx in &mut prob.design_boxes {
                    bx[0] *= sx;
                    bx[1] *= sx;
                    bx[2] *= sy;
                    bx[3] *= sy;
                }
            }
            log(&format!(
                "{comp}: connected acoustic domain '{}' (c = {:.1} m/s, rho = {:.3} kg/m^3, L = {:.3} m, H = {:.3} m, source = {}, mic = {})",
                ac.name,
                prob.c_air,
                prob.rho_air,
                prob.length,
                prob.height,
                ac.has_source,
                ac.has_mic,
            ));
        }
        prob.nx_phys = nx;
        prob.ny_phys = ny;
        let dx = prob.length / nx as f64;
        if !is_barrier {
            let x0 = (0.25 * prob.length).max(5.0 * dx);
            let x1 = (0.75 * prob.length).min(prob.length - 4.0 * dx);
            prob.design_boxes = vec![[x0, x1, 0.0, prob.height]];
            prob.passive_air_boxes = vec![[x0, x1, 0.30 * prob.height, 0.70 * prob.height]];
        }
        prob.opt.max_iter = max_iter;
        prob.opt.max_vol_frac = Some(vol_frac);
        prob.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx };
        let wave_beta_max = if max_iter >= 35 { 24.0 } else { 16.0 };
        prob.opt.beta_schedule = BetaSchedule {
            beta_init: 1.0,
            beta_max: wave_beta_max,
            factor: 2.0,
            step_iters: (max_iter / 4).max(4),
            start_iter: (max_iter / 5).max(3),
        };

        let sol = solve_acoustic_topopt(&prob)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let fallback_eval;
        let (init_samples, init_obj) = if !sol.initial_samples.is_empty() {
            (
                sol.initial_samples.as_slice(),
                sol.objective_history
                    .first()
                    .copied()
                    .unwrap_or(sol.objective),
            )
        } else {
            let mut cache = SparseComplexCache::new();
            let rho_init = vec![prob.opt.init_rho; sol.physical_rho.len()];
            fallback_eval = eval_acoustic_objective(&prob, &rho_init, false, &mut cache)?;
            (fallback_eval.samples.as_slice(), fallback_eval.objective)
        };

        let iters: Vec<f64> = (1..=sol.objective_history.len()).map(|i| i as f64).collect();
        push_curve(
            res,
            comp,
            "acoustic inverse-design objective",
            "iteration",
            "-",
            "-",
            iters,
            sol.objective_history.clone(),
        );

        let mut summary = BTreeMap::new();
        if is_barrier {
            let init_spl = init_samples.first().and_then(|s| s.zone_spl_db).unwrap_or(0.0);
            let final_spl = sol.samples.first().and_then(|s| s.zone_spl_db).unwrap_or(0.0);
            let atten_db = init_spl - final_spl;
            push_metric(res, comp, "initial_zone_spl_db", init_spl, "dB");
            push_metric(res, comp, "final_zone_spl_db", final_spl, "dB");
            push_metric(res, comp, "attenuation_db", atten_db, "dB");
            push_scalar_channel(res, comp, "attenuation_db", "dB", atten_db);
            summary.insert("attenuation_db".into(), atten_db);
            log(&format!(
                "{comp}: {prob_str} ({nx}x{ny}, Vf={vol_frac:.2}): zone SPL {init_spl:.2} -> {final_spl:.2} dB (attenuation {atten_db:+.2} dB), {} iters",
                sol.iterations
            ));
        } else {
            let init_tl = init_samples.first().and_then(|s| s.tl_db).unwrap_or(0.0);
            let final_tl = sol.samples.first().and_then(|s| s.tl_db).unwrap_or(0.0);
            push_metric(res, comp, "initial_tl_db", init_tl, "dB");
            push_metric(res, comp, "final_tl_db", final_tl, "dB");
            push_metric(res, comp, "tl_gain_db", final_tl - init_tl, "dB");
            push_scalar_channel(res, comp, "final_tl_db", "dB", final_tl);
            summary.insert("final_tl_db".into(), final_tl);
            log(&format!(
                "{comp}: {prob_str} ({nx}x{ny}, Vf={vol_frac:.2}): TL {init_tl:.2} -> {final_tl:.2} dB ({:+.2} dB gain), {} iters",
                final_tl - init_tl,
                sol.iterations
            ));
        }
        push_metric(res, comp, "volume_fraction", sol.volume_fraction, "-");
        push_metric(res, comp, "iterations", sol.iterations as f64, "-");

        let build_ac_rho_grid = |rho_vec: &[f64]| -> Vec<f64> {
            let mut g = vec![0.0_f64; nx * ny];
            for (&(ix_tot, iy_tot), &rho) in sol.design_elem_indices.iter().zip(rho_vec) {
                if ix_tot >= prob.pml_cells {
                    let ix = ix_tot - prob.pml_cells;
                    let iy = iy_tot;
                    if ix < nx && iy < ny {
                        g[iy * nx + ix] = rho;
                    }
                }
            }
            g
        };

        let rho_grid = build_ac_rho_grid(&sol.physical_rho);
        let bbox = ([0.0, 0.0], [prob.length, prob.height]);
        let final_col = row_to_col_major(nx, ny, &rho_grid);
        let final_contours =
            extract_density_contours_2d(bbox, nx, ny, &final_col, 0.5, "acoustic_obstacle");

        let mut overlays = BTreeMap::new();
        let mid_sample = sol.samples.get(sol.samples.len() / 2);
        let (pmag_opt, re_p_opt) = if let Some(ms) = mid_sample
            && ms.mag_field.len() == nx * ny
            && ms.re_field.len() == nx * ny
        {
            (Some(ms.mag_field.clone()), Some(ms.re_field.clone()))
        } else {
            let nny_tot = sol.ny_total + 1;
            if !sol.field.is_empty() && sol.field.len() == (sol.nx_total + 1) * nny_tot {
                let mut pmag = vec![0.0_f64; nx * ny];
                let mut re_p = vec![0.0_f64; nx * ny];
                for px in 0..nx {
                    let ix = px + prob.pml_cells;
                    for py in 0..ny {
                        let iy = py;
                        if ix < sol.nx_total && iy < sol.ny_total {
                            let n00 = ix * nny_tot + iy;
                            let n10 = (ix + 1) * nny_tot + iy;
                            let n11 = (ix + 1) * nny_tot + (iy + 1);
                            let n01 = ix * nny_tot + (iy + 1);
                            pmag[py * nx + px] = 0.25
                                * (sol.field[n00].norm()
                                    + sol.field[n10].norm()
                                    + sol.field[n11].norm()
                                    + sol.field[n01].norm());
                            re_p[py * nx + px] = 0.25
                                * (sol.field[n00].re
                                    + sol.field[n10].re
                                    + sol.field[n11].re
                                    + sol.field[n01].re);
                        }
                    }
                }
                (Some(pmag), Some(re_p))
            } else {
                (None, None)
            }
        };
        if let Some(pmag) = pmag_opt {
            overlays.insert("pressure_mag".into(), pmag);
        }
        if let Some(re_p) = re_p_opt {
            if let Some(f_re) = grid_row_major_to_field(
                comp,
                "2D Re(p) acoustic wave",
                "Pa",
                bbox,
                nx,
                ny,
                &re_p,
                vec![],
            ) {
                res.fields.push(f_re);
            }
            overlays.insert("re_p".into(), re_p);
        }

        let ac_ann = acoustic_wave_annotations(&prob);
        let mut snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: rho_grid,
            primary_label: "solid_density".into(),
            overlay_fields: overlays,
            contours: final_contours,
            summary_metrics: summary.clone(),
            annotations_2d: ac_ann.clone(),
            ..Default::default()
        };
        attach_extruded_3d_preview(
            &mut snap,
            0.15,
            [150, 162, 178, 240],
            &prob_str,
            Some(("pressure_mag", "Pa")),
            res,
            p.comp.id,
        );
        if let Some(f_rho) = snapshot_to_field(
            comp,
            "2D solid obstacle density",
            "-",
            &snap,
            false,
        ) {
            res.fields.push(f_rho);
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
        let n_m = sol.morph_snapshots.len();
        for (idx, (it_id, obj_val, rho_vec)) in sol.morph_snapshots.iter().enumerate() {
            if idx + 1 == n_m {
                break;
            }
            let rg = build_ac_rho_grid(rho_vec);
            let rg_col = row_to_col_major(nx, ny, &rg);
            let vf_m = rho_vec.iter().sum::<f64>() / rho_vec.len().max(1) as f64;
            let m_snap = TopologySnapshot {
                bbox_2d: bbox,
                grid_nx: nx,
                grid_ny: ny,
                primary_field: rg,
                primary_label: "solid_density".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(
                    bbox,
                    nx,
                    ny,
                    &rg_col,
                    0.5,
                    "acoustic_obstacle",
                ),
                summary_metrics: BTreeMap::from([("volume_fraction".into(), vf_m)]),
                annotations_2d: ac_ann.clone(),
                ..Default::default()
            };
            morph_steps.push((*it_id, *obj_val, m_snap));
        }
        if morph_steps.is_empty() {
            let init_rho = vec![prob.opt.init_rho; sol.physical_rho.len()];
            let rg = build_ac_rho_grid(&init_rho);
            let rg_col = row_to_col_major(nx, ny, &rg);
            let init_snap = TopologySnapshot {
                bbox_2d: bbox,
                grid_nx: nx,
                grid_ny: ny,
                primary_field: rg,
                primary_label: "solid_density".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(
                    bbox,
                    nx,
                    ny,
                    &rg_col,
                    0.5,
                    "acoustic_obstacle",
                ),
                summary_metrics: BTreeMap::from([("volume_fraction".into(), prob.opt.init_rho)]),
                annotations_2d: ac_ann,
                ..Default::default()
            };
            morph_steps.push((0usize, init_obj, init_snap));
        }
        morph_steps.push((sol.iterations.max(1), sol.objective, snap));
        res.topopt = Some(build_continuum_study_result(
            prob_str.clone(),
            "acoustic_objective",
            "-",
            true,
            &sol.objective_history,
            vec![ConstraintMargin::le(
                "volume_fraction",
                sol.volume_fraction,
                vol_frac + 1e-3,
                "-",
            )],
            summary,
            morph_steps,
            elapsed_ms,
        ));
    }

    Ok(())
}

// ------------------------------------------------------------------------------------ public runners

/// Runs every `omp::topopt` analysis component in `project`.
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let comps: Vec<&Component> = project
        .components
        .iter()
        .filter(|c| is_topopt_comp(&c.kind))
        .collect();
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let p = P {
            comp,
            project,
            case,
        };
        let sub_prog = |f: f64, msg: &str| {
            if let Some(cb) = progress {
                cb((i as f64 + f.clamp(0.0, 1.0)) / n as f64, msg);
            }
        };
        let sub_ref: Option<&dyn Fn(f64, &str)> = progress.map(|_| &sub_prog as &dyn Fn(f64, &str));
        match comp.kind.as_str() {
            TOPOPT_IPM_MOTOR => run_topopt_ipm_motor(&p, res, cancel, sub_ref, log)?,
            TOPOPT_IMPLICIT_HOUSING => run_topopt_implicit_housing(&p, res, cancel, sub_ref, log)?,
            TOPOPT_FLUID_CHT => run_topopt_fluid_cht(&p, res, cancel, sub_ref, log)?,
            TOPOPT_SOLID_ADV => run_topopt_solid_adv(&p, res, cancel, sub_ref, log)?,
            TOPOPT_WAVE => run_topopt_wave(&p, res, cancel, sub_ref, log)?,
            _ => {}
        }
    }
    if let Some(cb) = progress {
        cb(1.0, "Topology optimization complete");
    }
    Ok(())
}

/// Convenience standalone runner constructing an empty `CaseResult` and executing [`run`].
pub fn run_standalone(project: &Project, case: usize) -> Result<CaseResult, String> {
    let mut res = crate::run::empty_result(project, case);
    let cancel = AtomicBool::new(false);
    let mut logs = Vec::new();
    run(project, case, &mut res, &cancel, None, &mut |s| {
        logs.push(s.to_string())
    })?;
    res.log = logs;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_inverted_tets_ignores_non_tet_shapes_and_catches_inverted_tet4() {
        // Valid 2D Tri3 mesh: elements have 3 nodes and must not be counted as inverted tets.
        let tri_mesh = Mesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            elems: vec![vec![0, 1, 2], vec![1, 3, 2]],
            shape: ElemShape::Tri3,
            ..Mesh::default()
        };
        assert_eq!(count_inverted_tets(&tri_mesh), 0);

        // Valid 3D Hex8 mesh: first 4 vertices are coplanar (tet_volume == 0), so without the
        // shape guard it would falsely report an inverted tet.
        let hex_mesh = Mesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            elems: vec![vec![0, 1, 2, 3, 4, 5, 6, 7]],
            shape: ElemShape::Hex8,
            ..Mesh::default()
        };
        assert_eq!(count_inverted_tets(&hex_mesh), 0);

        // Tet4 mesh with one positive-volume tet and one inverted (negative-volume) tet.
        let tet_mesh = Mesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            elems: vec![
                vec![0, 1, 2, 3], // +1/6
                vec![0, 2, 1, 3], // -1/6 (inverted)
            ],
            shape: ElemShape::Tet4,
            ..Mesh::default()
        };
        assert_eq!(count_inverted_tets(&tet_mesh), 1);
    }
}
