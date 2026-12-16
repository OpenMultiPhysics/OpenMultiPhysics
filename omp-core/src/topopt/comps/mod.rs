//! Model-map analysis components for the general-purpose Implicit & Multi-Physics Topology
//! Optimization Platform (`omp::topopt`):
//!
//! | Kind | Parametrization & Solver Core | Primary Outputs |
//! |---|---|---|
//! | `topopt_ipm_motor` | Cascaded 4-stage IPM rotor optimization ([`CachedStatorMotorHarness`] + [`run_topopt_study`]) | Magnet mass reduction, WLTC efficiency, overspeed von Mises stress, hot demagnetization margin, Pareto front, 2D rotor field & `TopOptStudyResult` |
//! | `topopt_implicit_housing` | 3D parametric implicit ribbed gearbox housing or graded TPMS panel ([`GearboxHousingTopOpt`], [`GradedTpmsPanelTopOpt`] + [`run_topopt_study`]) | Mass, static compliance, peak von Mises stress, lights-out rebuild & watertightness telemetry, 2D mid-plane preview & `TopOptStudyResult` |
//! | `topopt_fluid_cht` | 2D staggered-MAC Darcy–Brinkman fluid & conjugate heat transfer ([`solve_fluid_cht_topopt`] or [`ImplicitChannelChtPhysics`]) | Pressure drop, peak heated temperature, dissipation reduction ratio, 2D density/temperature/velocity fields & `TopOptStudyResult` |
//! | `topopt_solid_adv` | Unstructured 2D `Tri3` continuum MMA optimization ([`crate::topopt::mma::MmaSolver`] + [`eval_compliance_and_ks_stress_unstructured`], [`LangelaarAmFilter`], [`eval_compliant_mechanism_unstructured`], [`eval_modal_unstructured`], [`eval_thermal_conduction_unstructured`]) | Initial/final objective, constraint satisfaction, convergence curve, 2D physical density (and physics) field & `TopOptStudyResult` |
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

mod fluid_cht;
mod helpers;
mod motor_housing;
pub mod params;
mod solid_adv;
mod wave_solid_3d;

pub use helpers::validate;
pub use params::{
    TopoptFluidChtParams, TopoptImplicitHousingParams, TopoptIpmMotorParams, TopoptSolid3dParams, TopoptSolidAdvParams,
    TopoptWaveParams,
};

use fluid_cht::run_topopt_fluid_cht;
use motor_housing::{run_topopt_implicit_housing, run_topopt_ipm_motor};
use solid_adv::run_topopt_solid_adv;
use wave_solid_3d::{run_topopt_solid_3d, run_topopt_wave};

use std::sync::atomic::{AtomicBool, Ordering};

use crate::comp_def::{Cat, CompDef, Dim, Domain, Physics, Side, interface};
use crate::model::{Component, Project};
use crate::params::P;
use crate::run::CaseResult;

pub const TOPOPT_IPM_MOTOR: &str = "topopt_ipm_motor";
pub const TOPOPT_IMPLICIT_HOUSING: &str = "topopt_implicit_housing";
pub const TOPOPT_FLUID_CHT: &str = "topopt_fluid_cht";
pub const TOPOPT_SOLID_ADV: &str = "topopt_solid_adv";
pub const TOPOPT_SOLID_3D: &str = "topopt_solid_3d";
pub const TOPOPT_WAVE: &str = "topopt_wave";

/// All model-map topology optimization study component kinds exposed by `omp::topopt`.
pub const KINDS: &[&str] =
    &[TOPOPT_IPM_MOTOR, TOPOPT_IMPLICIT_HOUSING, TOPOPT_FLUID_CHT, TOPOPT_SOLID_ADV, TOPOPT_SOLID_3D, TOPOPT_WAVE];

pub const MOTOR_PRESETS: &[&str] = &["EV 150kW Hairpin IPM", "ORNL 2010 Prius IPM"];
pub const MOTOR_PARAM_MODES: &[&str] = &["Implicit MMV (Capsules)", "Implicit B-Spline Level-Set"];
pub const MOTOR_SEARCH_METHODS: &[&str] =
    &["Auto", "Batch cEHVI BO", "Surrogate NSGA-II", "CMA-ES", "Hybrid BO + Polish"];

pub const ASSEMBLY_KINDS: &[&str] = &[
    "Ribbed Gearbox Housing 3D",
    "Graded TPMS Panel 3D (Gyroid)",
    "Graded TPMS Panel 3D (Schwarz-P)",
    "Graded TPMS Panel 3D (Diamond)",
    "Custom CAD Domain (Mode B/D)",
];
pub const CUSTOM_CAD_PARAM_MODES: &[&str] =
    &["B-Spline Level-Set (Mode B)", "Graded TPMS Infill (Mode D)", "Parametric Capsules (Mode A)"];
pub const HOUSING_SEARCH_METHODS: &[&str] =
    &["Auto", "Batch cEHVI BO", "Surrogate NSGA-II", "CMA-ES", "Hybrid BO + Polish"];

pub const FLUID_CHT_DIM_MODES: &[&str] = &["2D (Planar)", "3D (Volumetric)"];
pub const FLUID_CHT_PROBLEMS: &[&str] = &[
    "Cold Plate CHT 2D",
    "Multi-Die SiC Inverter Cold Plate CHT",
    "Pipe Bend 90 deg",
    "Diffuser 2D",
    "Implicit Channel CHT (MMV)",
    "Manifold Splitter 3D",
];

pub const SOLID_3D_PROBLEMS: &[&str] =
    &["3D Cantilever Bracket", "3D L-Bracket", "3D Aerospace Clevis", "3D MBB Beam", "Connected CAD Domain"];
pub const SOLID_3D_FILTERS: &[&str] = &["Cone Density", "Helmholtz PDE"];
pub const BUILD_DIRECTIONS: &[&str] = &["+Z", "-Z", "+Y", "-Y", "+X", "-X"];
pub const DRAW_MODES: &[&str] = &["None", "Casting Single", "Casting Split", "Extrusion"];
pub const ISO_EXTRACT_METHODS: &[&str] = &["Marching Tetrahedra", "Dual Contouring"];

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
        TOPOPT_SOLID_3D => vec![Physics::Mechanics],
        TOPOPT_WAVE => vec![Physics::Electric, Physics::Magnetic, Physics::Acoustics],
        _ => vec![Physics::Mechanics],
    }
}

/// Model-reference notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        TOPOPT_IPM_MOTOR => {
            "Cascaded 4-stage multi-physics Interior Permanent Magnet (IPM) rotor topology optimization combining implicit SDF flux barriers, overspeed centrifugal cyclic stress, hot demagnetization, and WLTC Class 3b drive-cycle efficiency.\n\n\
- Model-map wiring: connect 'machine' (Magnetic) to a 2D Magnetic Domain (mag_domain_2d) carrying stack length, windings, and magnets, and optionally connect 'shaft' (Shaft) to a Shaft component providing maximum speed.\n\
- Parametrizations: Mode A parametric Moving Morphable Voids (MMV capsules) or Mode B free-form cubic B-spline level-set pockets with buried V-magnets.\n\
- Feasibility cascade: Stage 0 SDF DFM & bridge checks (< 1 ms) -> Stage 1 overspeed cyclic stress -> Stage 2 peak MTPA / field-weakening torque & hot demagnetization -> Stage 3 adaptive MachineLut & WLTC efficiency.\n\
- Outputs: magnet mass reduction, WLTC efficiency, overspeed von Mises stress, demagnetization margin, convergence & Pareto curves, 2D rotor field visualization, and full TopOptStudyResult archive."
        }
        TOPOPT_IMPLICIT_HOUSING => {
            "3D lights-out implicit assembly and spatially graded Triply Periodic Minimal Surface (TPMS) topology optimization with zero-CAD-failure SDF rebuilds, 3D DFM/DfAM gating, and conforming Tet4 elasticity/modal solves.\n\n\
- Model-map wiring: connect 'part' (Mech) to an FE Solid Part (fe_solid) with its material properties, optional CAD twin link, and wired fixed_support / force boundary conditions.\n\
- Assemblies: 8-variable cast ribbed aluminum gearbox housing (with optional 3D modal frequency stage and Sobol lights-out rebuild benchmark) or 6-variable spatially graded Gyroid / Schwarz-P / Diamond TPMS sandwich panel.\n\
- Outputs: mass, static compliance, peak von Mises stress, rebuild & watertight surface reliability telemetry, convergence & Pareto curves, 2D mid-plane section field, and TopOptStudyResult archive."
        }
        TOPOPT_FLUID_CHT => {
            "2D incompressible Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization on a staggered Marker-and-Cell (MAC) finite-volume grid with exact coupled discrete adjoints.\n\n\
- Model-map wiring: connect 'fluid' (Fluid) to a CFD Fluid Domain (cfd_domain) with wired inlet/outlet/body components, and optionally connect 'heat' (Heat) to a thermal network (th_heat_source) supplying power dissipation.\n\
- Benchmarks: 2D power-module cold plate CHT (Pareto pressure drop vs. KS peak temperature), Borrvall–Petersson 90-degree pipe bend, 2D diffuser, and Mode A implicit dual-branch capsule cold plate.\n\
- Outputs: pressure drop, peak heated temperature, dissipation reduction ratio, convergence / Pareto curves, 2D physical density, velocity magnitude, and temperature fields, plus TopOptStudyResult snapshot."
        }
        TOPOPT_SOLID_ADV => {
            "2D continuum multi-constraint structural and thermal topology optimization on unstructured Tri3 meshes driven by generalized MMA with exact discrete adjoints.\n\n\
- Model-map wiring: connect 'part' (Mech) to an FE Solid Part (fe_solid) or FE Shell Part (fe_shell) carrying geometry, material properties (E, nu, rho, k), and wired supports, forces, springs (tsda), or thermal boundary conditions.\n\
- Benchmarks & map mode: qp-relaxed KS stress-constrained bracket/L-bracket, Langelaar 45-degree AM overhang-filtered bracket/L-bracket, 3-field robust / nominal compliant gripper, RAMP/Pedersen modal frequency cantilever, conductive heat spreader, and direct Connected Part (from map) mode.\n\
- Outputs: initial/final objective, constraint satisfaction margins, convergence history, 2D physical density (and stress/temperature) field, and TopOptStudyResult snapshot."
        }
        TOPOPT_SOLID_3D => {
            "3D continuum Hex8 SIMP structural topology optimization with SA-AMG-PCG / sparse Cholesky elasticity, 3D Langelaar 45-degree AM overhang filtering, casting/extrusion draw-direction filtering, Wu-Guest local maximum-member-thickness capping, virtual-Poisson enclosed-void powder-drain constraints, linearized 3D buckling verification, and Marching Tetrahedra / Dual Contouring 3D iso-surface extraction.\n\n\
- Model-map wiring: connect 'part' (Mech) to a 3D FE Solid Part (fe_solid) carrying material properties (E, nu, rho), optional CAD assembly / geometry asset (DesignZone / PassiveSolid / PassiveVoid), and wired fixed_support / force / pressure boundary conditions.\n\
- Presets & CAD mode: 3D Cantilever Bracket, 3D L-Bracket, 3D Aerospace Clevis, 3D MBB Beam, or Connected CAD Domain.\n\
- Outputs: compliance, peak von Mises stress, max displacement, optional critical buckling factor lambda_1, multi-field 3D surface mesh (Density, Von Mises Stress, Displacement), VolumeField3D for live iso-thresholding & ParaView .vtu export, and 3D engineering annotations."
        }
        TOPOPT_WAVE => {
            "2D frequency-domain electromagnetic (RF/photonics) and acoustic wave inverse design using complex Helmholtz FEM with UPML absorbing layers, exact Wirtinger adjoints, density filtering, and Heaviside continuation.\n\n\
- Model-map wiring: connect 'waveguide' (Magnetic) to an RF Waveguide 2D (rf_waveguide_2d) for RF/photonics problems, and/or connect 'acoustic' (Acoustic) to an Acoustic Fluid Domain (ac_domain) with wired sources and microphones for acoustic problems.\n\
- Benchmarks: X-band WR-90 bandpass filter, WR-90 TE10->TE20 mode converter, 90-degree dielectric photonic bend, reactive open-corridor acoustic duct muffler, and half-space outdoor sound barrier.\n\
- Outputs: initial/final |S21|^2 and |S11|^2 or Transmission Loss / attenuation [dB], convergence history, 2D permittivity/density field, and TopOptStudyResult snapshot."
        }
        _ => "",
    }
}

/// Per-attribute help overrides for `omp::topopt` (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes lookup for `omp::domain_registry`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    let n = notes(kind);
    if n.is_empty() { None } else { Some(n) }
}

/// Library definitions for all six `omp::topopt` model-map analysis components.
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
            params: TopoptIpmMotorParams::param_defs(),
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
            params: TopoptImplicitHousingParams::param_defs(),
        },
        CompDef {
            kind: TOPOPT_FLUID_CHT,
            name: "Fluid & CHT Cold-Plate TopOpt (Darcy-Brinkman)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "CHT",
            chrono: "TopOpt CHT: 2D/3D staggered-MAC Darcy-Brinkman fluid & conjugate heat transfer",
            description: "2D planar or 3D volumetric Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization on a staggered MAC grid with exact coupled discrete adjoints, supporting Mode C MMA/GCMMA continuum optimization and Mode A implicit MMV channel capsules. Wire 'fluid' to a CFD Fluid Domain (cfd_domain) and optionally 'heat' to a thermal heat source network.",
            interfaces: vec![
                interface("fluid", Domain::Fluid, false, Side::Left),
                interface("heat", Domain::Heat, false, Side::Bottom),
            ],
            params: TopoptFluidChtParams::param_defs(),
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
            params: TopoptSolidAdvParams::param_defs(),
        },
        CompDef {
            kind: TOPOPT_SOLID_3D,
            name: "Continuum 3D Structural TopOpt (Hex8 / AM / Stress)",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[],
            icon: "S3D",
            chrono: "TopOpt 3D Solid: Hex8 SIMP/MMA with SA-AMG-PCG, 3D Langelaar AM overhang, draw-direction, local volume cap & buckling check",
            description: "3D continuum Hex8 SIMP structural topology optimization with automatic SA-AMG-PCG / sparse Cholesky elasticity, 3D Langelaar 45-deg AM overhang filtering, casting draw-direction filtering, local maximum-member-thickness capping, enclosed-void powder-drain constraints, optional linearized buckling check, and Marching Tetrahedra / Dual Contouring 3D iso-surface & VolumeField3D output. Wire 'part' to a 3D FE Solid Part (fe_solid).",
            interfaces: vec![interface("part", Domain::Mech, false, Side::Left)],
            params: TopoptSolid3dParams::param_defs(),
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
            params: TopoptWaveParams::param_defs(),
        },
    ]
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
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_topopt_comp(&c.kind)).collect();
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::exec::STOPPED.into());
        }
        let p = P { comp, project, case };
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
            TOPOPT_SOLID_3D => run_topopt_solid_3d(&p, res, cancel, sub_ref, log)?,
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
    run(project, case, &mut res, &cancel, None, &mut |s| logs.push(s.to_string()))?;
    res.log = logs;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use crate::fe::{ElemShape, Mesh};
    use crate::topopt::driver::count_inverted_tets;

    #[test]
    fn count_inverted_tets_ignores_non_tet_shapes_and_catches_inverted_tet4() {
        // Valid 2D Tri3 mesh: elements have 3 nodes and must not be counted as inverted tets.
        let tri_mesh = Mesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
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
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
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
