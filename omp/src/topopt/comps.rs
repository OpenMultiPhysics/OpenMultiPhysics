//! Model-map analysis components for the general-purpose Implicit & Multi-Physics Topology
//! Optimization Platform (`omp::topopt`):
//!
//! | Kind | Parametrization & Solver Core | Primary Outputs |
//! |---|---|---|
//! | `topopt_ipm_motor` | Cascaded 4-stage IPM rotor optimization ([`CachedStatorMotorHarness`] + [`run_topopt_study`]) | Magnet mass reduction, WLTC efficiency, overspeed von Mises stress, hot demagnetization margin, Pareto front, 2D rotor field & `TopOptStudyResult` |
//! | `topopt_implicit_housing` | 3D parametric implicit ribbed gearbox housing or graded TPMS panel ([`GearboxHousingTopOpt`], [`GradedTpmsPanelTopOpt`] + [`run_topopt_study`]) | Mass, static compliance, peak von Mises stress, lights-out rebuild & watertightness telemetry, 2D mid-plane preview & `TopOptStudyResult` |
//! | `topopt_fluid_cht` | 2D staggered-MAC Darcy–Brinkman fluid & conjugate heat transfer ([`solve_fluid_cht_topopt`] or [`ImplicitChannelChtPhysics`]) | Pressure drop, peak heated temperature, dissipation reduction ratio, 2D density/temperature/velocity fields & `TopOptStudyResult` |
//! | `topopt_solid_adv` | Unstructured 2D `Tri3` continuum MMA optimization ([`MmaSolver`] + [`eval_compliance_and_ks_stress_unstructured`], [`LangelaarAmFilter`], [`eval_compliant_mechanism_unstructured`], [`eval_modal_unstructured`], [`eval_thermal_conduction_unstructured`]) | Initial/final objective, constraint satisfaction, convergence curve, 2D physical density (and physics) field & `TopOptStudyResult` |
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

use super::eval_assembly::{
    GearboxHousingTopOpt, GradedTpmsPanelTopOpt, run_lights_out_rebuild_benchmark,
};
use super::eval_fluid_cht::{
    FluidChtObjective, FluidChtProblem, FluidChtTopOptConfig, ImplicitChannelChtPhysics,
    solve_fluid_cht_topopt,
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
    AcousticTopOptProblem, RfTopOptProblem, SparseComplexCache, WaveFilterKind,
    eval_acoustic_objective, eval_rf_objective, solve_acoustic_topopt, solve_rf_topopt,
};
use super::mma::{
    BetaSchedule, BuildDirection, ConeFilter, HeavisideProjection, LangelaarAmFilter, MmaConfig,
    MmaSolver, RobustTriplet,
};
use super::orchestrator::{
    TopOptCandidate, TopOptSearchMethod, TopOptStudyConfig, TopOptStudyResult, run_topopt_study,
};
use super::{
    ConstraintMargin, SurfaceMeshPreview, TopOptMode, TopOptPhysics, TopologySnapshot,
    extract_density_contours_2d,
};
use crate::assemble::{P, TriSurf, Visual};
use crate::fe::implicit_mesh::mesh_implicit_multiregion_3d;
use crate::fe::{ElemShape, Mesh, MeshParams, tet_volume};
use crate::geom::export_implicit::extract_surface_3d;
use crate::geom::implicit::TpmsKind;
use crate::library::{Cat, CompDef, Dim, Physics, choice, int, num};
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

/// All standalone component kinds exposed by the `omp::topopt` platform.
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
    "Pipe Bend 90 deg",
    "Diffuser 2D",
    "Implicit Channel CHT (MMV)",
];

pub const SOLID_ADV_PROBLEMS: &[&str] = &[
    "Stress-Constrained Bracket 2D",
    "AM Overhang Bracket (Langelaar)",
    "Compliant Force Inverter 2D",
    "Modal Frequency Cantilever 2D",
    "Thermal Heat Spreader 2D",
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

/// Whether the model holds only `omp::topopt` standalone analysis components.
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
- Parametrizations: Mode A parametric Moving Morphable Voids (MMV capsules) or Mode B free-form cubic B-spline level-set pockets with buried V-magnets.\n\
- Feasibility cascade: Stage 0 SDF DFM & bridge checks (< 1 ms) -> Stage 1 overspeed cyclic stress -> Stage 2 peak MTPA / field-weakening torque & hot demagnetization -> Stage 3 adaptive MachineLut & WLTC efficiency.\n\
- Outputs: magnet mass reduction, WLTC efficiency, overspeed von Mises stress, demagnetization margin, convergence & Pareto curves, 2D rotor field visualization, and full TopOptStudyResult archive.\n\
- Runs on its own (standalone study component).",
        TOPOPT_IMPLICIT_HOUSING => "3D lights-out implicit assembly and spatially graded Triply Periodic Minimal Surface (TPMS) topology optimization with zero-CAD-failure SDF rebuilds, 3D DFM/DfAM gating, and conforming Tet4 elasticity/modal solves.\n\n\
- Assemblies: 8-variable cast ribbed aluminum gearbox housing (with optional 3D modal frequency stage and Sobol lights-out rebuild benchmark) or 6-variable spatially graded Gyroid / Schwarz-P / Diamond TPMS sandwich panel.\n\
- Outputs: mass, static compliance, peak von Mises stress, rebuild & watertight surface reliability telemetry, convergence & Pareto curves, 2D mid-plane section field, and TopOptStudyResult archive.\n\
- Runs on its own (standalone study component).",
        TOPOPT_FLUID_CHT => "2D incompressible Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization on a staggered Marker-and-Cell (MAC) finite-volume grid with exact coupled discrete adjoints.\n\n\
- Benchmarks: 2D power-module cold plate CHT (Pareto pressure drop vs. KS peak temperature), Borrvall–Petersson 90-degree pipe bend, 2D diffuser, and Mode A implicit dual-branch capsule cold plate.\n\
- Outputs: pressure drop, peak heated temperature, dissipation reduction ratio, convergence / Pareto curves, 2D physical density, velocity magnitude, and temperature fields, plus TopOptStudyResult snapshot.\n\
- Runs on its own (standalone study component).",
        TOPOPT_SOLID_ADV => "2D continuum multi-constraint structural and thermal topology optimization on unstructured Tri3 meshes driven by generalized MMA with exact discrete adjoints.\n\n\
- Benchmarks: qp-relaxed KS stress-constrained bracket, Langelaar 45-degree AM overhang-filtered bracket, 3-field robust compliant force inverter, RAMP/Pedersen modal frequency cantilever, and conductive heat spreader.\n\
- Outputs: initial/final objective, constraint satisfaction margins, convergence history, 2D physical density (and stress/temperature) field, and TopOptStudyResult snapshot.\n\
- Runs on its own (standalone study component).",
        TOPOPT_WAVE => "2D frequency-domain electromagnetic (RF/photonics) and acoustic wave inverse design using complex Helmholtz FEM with UPML absorbing layers, exact Wirtinger adjoints, density filtering, and Heaviside continuation.\n\n\
- Benchmarks: X-band WR-90 bandpass filter, WR-90 TE10->TE20 mode converter, 90-degree dielectric photonic bend, reactive open-corridor acoustic duct muffler, and half-space outdoor sound barrier.\n\
- Outputs: initial/final |S21|^2 and |S11|^2 or Transmission Loss / attenuation [dB], convergence history, 2D permittivity/density field, and TopOptStudyResult snapshot.\n\
- Runs on its own (standalone study component).",
        _ => "",
    }
}

/// Library definitions for all five `omp::topopt` standalone analysis components.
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
            description: "Multi-objective IPM traction motor rotor topology optimization minimizing magnet mass and maximizing WLTC Class 3b efficiency subject to DFM bridge rules, overspeed centrifugal cyclic stress, peak/high-speed torque envelope, and hot demagnetization limits. Runs on its own (no connections).",
            interfaces: vec![],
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
            description: "3D lights-out implicit assembly and spatially graded TPMS lattice topology optimization with 3D DFM/DfAM gating, conforming Tet4 elasticity and optional modal frequency constraints, and optional Sobol rebuild reliability benchmarking. Runs on its own (no connections).",
            interfaces: vec![],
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
            description: "2D Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization on a staggered MAC grid with exact coupled discrete adjoints, supporting Mode C MMA continuum optimization and Mode A implicit MMV channel capsules. Runs on its own (no connections).",
            interfaces: vec![],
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
            description: "2D unstructured Tri3 continuum topology optimization driven by generalized MMA with exact discrete adjoints for qp-relaxed KS stress constraints, Langelaar 45-deg AM overhang filtering, 3-field robust compliant force inversion, RAMP/Pedersen modal eigenfrequency maximization, and conductive heat spreading. Runs on its own (no connections).",
            interfaces: vec![],
            params: vec![
                choice("problem", "Structural / thermal benchmark", "Problem", SOLID_ADV_PROBLEMS, SOLID_ADV_PROBLEMS[0]),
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
            description: "2D electromagnetic RF/photonics and acoustic wave inverse design using complex Helmholtz FEM with UPML terminations, exact Wirtinger adjoint sensitivities, density filtering, and Heaviside continuation. Runs on its own (no connections).",
            interfaces: vec![],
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
    if !topopt_comp_only(project) {
        for c in &comps {
            err(
                out,
                c.id,
                "Topology optimization study components run on their own: place them in a model without other component families".into(),
            );
        }
        return;
    }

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
    let (param_mode, topopt_mode) = if mode_str.contains("B-Spline") {
        (
            MotorParamMode::BSplineVShape {
                nu: 4,
                nv: 3,
                theta_margin_rad: 0.04,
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
    let study = run_topopt_study(&harness, &cfg, cancel, None)?;
    if let Some(cb) = progress {
        cb(0.92, "Extracting IPM motor KPIs, Pareto front & rotor field");
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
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

/// Counts tetrahedral elements with non-positive signed volume in a `Tet4` mesh.
fn count_inverted_tets(mesh: &Mesh) -> usize {
    mesh.elems
        .iter()
        .filter(|el| {
            if el.len() < 4 {
                return true;
            }
            let vol = tet_volume(
                mesh.nodes[el[0] as usize],
                mesh.nodes[el[1] as usize],
                mesh.nodes[el[2] as usize],
                mesh.nodes[el[3] as usize],
            );
            !vol.is_finite() || vol <= 0.0
        })
        .count()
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

    let mut tpms_prob_opt: Option<GradedTpmsPanelTopOpt> = None;
    let study = if is_gearbox {
        let mut prob = GearboxHousingTopOpt::default();
        prob.sigma_allow_pa = sigma_allow_mpa * 1e6;
        prob.enable_modal_stage = enable_modal;
        prob.min_freq_hz = f1_min_hz;
        // Align with GearboxHousingTopOpt::run_stage1 effective clamps ([9, 16] mm size, [6, 0.72*size] mm min_size).
        prob.mesh_size_m = (mesh_size_mm * 1e-3).clamp(0.009, 0.016);
        prob.mesh_min_size_m = (0.72 * prob.mesh_size_m).clamp(0.0060, 0.72 * prob.mesh_size_m);
        prob.mesh_refine_passes = if prob.mesh_size_m <= 0.012 { 1 } else { 0 };
        run_topopt_study(&prob, &cfg, cancel, None)?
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

    if prob_str.contains("Implicit Channel") {
        let mut phys = ImplicitChannelChtPhysics::cold_plate_capsules(nx, ny, vol_frac, 2)?;
        if reynolds > 1e-6 {
            phys.problem.include_convection = true;
            // Characteristic inlet height 0.024 m, peak inlet speed 0.02 m/s, rho = 1000 kg/m^3.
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
        if let Some(ref mut base) = study.baseline_candidate
            && let Some(ref mut snap) = base.snapshot
        {
            normalize_cht_snap(snap);
        }
        for cand in &mut study.candidates {
            if let Some(ref mut snap) = cand.snapshot {
                normalize_cht_snap(snap);
            }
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
    let is_cht = prob_str.contains("Cold Plate");
    let mut prob = if prob_str.contains("Pipe Bend") {
        FluidChtProblem::pipe_bend_2d(nx, ny, vol_frac)
    } else if prob_str.contains("Diffuser") {
        FluidChtProblem::diffuser_2d(nx, ny, vol_frac)
    } else {
        FluidChtProblem::cold_plate_cht_2d(nx, ny, vol_frac)
    };

    if is_cht {
        if reynolds > 1e-6 {
            prob.include_convection = true;
            let mu = (prob.rho_fluid_kg_m3 * 0.02 * 0.024 / reynolds).clamp(1e-5, 1.0);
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

    prob.topopt_cfg = FluidChtTopOptConfig {
        max_iter,
        use_heaviside: true,
        beta_schedule: BetaSchedule {
            beta_init: 1.0,
            beta_max: 8.0,
            factor: 2.0,
            step_iters: (max_iter / 3).max(5),
            start_iter: (max_iter / 3).max(5),
        },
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
        mesh_3d: None,
    };
    let snap = TopologySnapshot {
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
        mesh_3d: None,
    };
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
    let morph_steps = vec![(0usize, init_obj, init_snap), (sol.iterations.max(1), final_obj, snap)];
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

/// Builds a clean 2D structured `Tri3` mesh on `[0, lx] x [0, ly]` where cell `c = ix * ny + iy`
/// splits into two CCW triangles at element indices `2 * c` and `2 * c + 1`.
fn build_rect_tri3_mesh(nx: usize, ny: usize, lx: f64, ly: f64) -> (Mesh, Vec<[f64; 3]>, Vec<f64>) {
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for ix in 0..=nx {
        let x = ix as f64 * dx;
        for iy in 0..=ny {
            let y = iy as f64 * dy;
            nodes.push([x, y, 0.0]);
        }
    }
    let nid = |ix: usize, iy: usize| -> u32 { (ix * (ny + 1) + iy) as u32 };
    let n_cells = nx * ny;
    let mut elems = Vec::with_capacity(2 * n_cells);
    let mut centroids = Vec::with_capacity(n_cells);
    let cell_vol = dx * dy;
    for ix in 0..nx {
        for iy in 0..ny {
            let n00 = nid(ix, iy);
            let n10 = nid(ix + 1, iy);
            let n11 = nid(ix + 1, iy + 1);
            let n01 = nid(ix, iy + 1);
            elems.push(vec![n00, n10, n11]);
            elems.push(vec![n00, n11, n01]);
            centroids.push([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dy, 0.0]);
        }
    }
    let mut mesh = Mesh {
        nodes,
        elems,
        shape: ElemShape::Tri3,
        elem_region: vec![0; 2 * n_cells],
        ..Default::default()
    };
    mesh.finalize();
    (mesh, centroids, vec![cell_vol; n_cells])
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
    let nx = p_int(p, "nx")?.clamp(6, 120) as usize;
    let ny = p_int(p, "ny")?.clamp(4, 80) as usize;
    let vol_frac = p_num(p, "vol_frac")?.clamp(0.05, 0.95);
    let r_min_cells = p_num(p, "r_min")?.max(0.5);
    let sigma_allow_mpa = p_num(p, "sigma_allow_mpa")?;
    let max_iter = p_int(p, "max_iter")?.clamp(2, 200) as usize;

    let (lx, ly, thickness) = if prob_str.contains("Compliant") {
        (0.10, 0.05, 0.005)
    } else if prob_str.contains("Modal") {
        (0.24, 0.08, 0.010)
    } else if prob_str.contains("Thermal") {
        (0.10, 0.10 * (ny as f64 / nx as f64).clamp(0.4, 1.2), 0.005)
    } else {
        (0.20, 0.10, 0.010)
    };

    let (mesh, centroids, cell_vols) = build_rect_tri3_mesh(nx, ny, lx, ly);
    let n_cells = nx * ny;
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let r_min_m = r_min_cells * dx.max(dy);
    let cone = ConeFilter::new(&centroids, &cell_vols, r_min_m)?;
    let nid = |ix: usize, iy: usize| -> usize { ix * (ny + 1) + iy };

    let solver_opts = SolidSolverOptions::default();
    let mut cache = SolidSolverCache::default();

    let mut x = vec![vol_frac; n_cells];
    let mut rho_phys_cell = vec![vol_frac; n_cells];
    let mut obj_hist = Vec::with_capacity(max_iter);
    let mut secondary_field_name: Option<(String, String, Vec<f64>)> = None;
    let mut constraints_final = Vec::new();
    let mut extra_metrics: BTreeMap<String, f64> = BTreeMap::new();
    let obj_label: &str;
    let obj_unit: &str;

    let bbox = ([0.0, 0.0], [lx, ly]);
    let region_name = if prob_str.contains("Thermal") {
        "copper_spreader"
    } else {
        "structural_steel"
    };
    let snap_iters = [
        0usize,
        (max_iter / 3).max(1),
        ((2 * max_iter) / 3).max(2),
    ];
    let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
    let make_solid_snap = |rho_col: &[f64],
                           overlay: Option<(&str, &[f64])>,
                           summary: BTreeMap<String, f64>|
     -> TopologySnapshot {
        let mut overlay_fields = BTreeMap::new();
        if let Some((ov_key, ov_col)) = overlay
            && ov_col.len() == n_cells
        {
            overlay_fields.insert(ov_key.to_string(), col_to_row_major(nx, ny, ov_col));
        }
        TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: col_to_row_major(nx, ny, rho_col),
            primary_label: "physical_density".into(),
            overlay_fields,
            contours: extract_density_contours_2d(bbox, nx, ny, rho_col, 0.5, region_name),
            summary_metrics: summary,
            mesh_3d: None,
        }
    };

    if prob_str.contains("Stress-Constrained") {
        obj_label = "compliance";
        obj_unit = "J";
        let e0 = 200.0e9;
        let nu = 0.30;
        let ws = SolidFemWorkspace::new_elastic_only(&mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp {
            p: 3.0,
            e0,
            e_min: 1e-9 * e0,
        };
        let mut fixed = Vec::new();
        for iy in 0..=ny {
            let n = nid(0, iy);
            fixed.push((2 * n, 0.0));
            fixed.push((2 * n + 1, 0.0));
        }
        let mut loads = vec![0.0; ws.ndof()];
        let mid_y = ny / 2;
        let mut load_nodes: Vec<usize> = vec![mid_y.saturating_sub(1), mid_y, (mid_y + 1).min(ny)];
        load_nodes.sort_unstable();
        load_nodes.dedup();
        let f_per = -4000.0 / load_nodes.len() as f64;
        for iy in load_nodes {
            loads[2 * nid(nx, iy) + 1] += f_per;
        }
        let sigma_allow_pa = sigma_allow_mpa * 1e6;
        let agg = StressAggregation::Ks {
            rho_ks: 10.0,
            sigma_ref: sigma_allow_pa,
        };
        let mut mma_cfg = MmaConfig::new(n_cells, 2);
        mma_cfg.move_limit = 0.15;
        let mut mma = MmaSolver::new(mma_cfg)?;
        let beta_sched = BetaSchedule {
            beta_init: 1.0,
            beta_max: 8.0,
            factor: 2.0,
            step_iters: (max_iter / 3).max(8),
            start_iter: (max_iter / 3).max(8),
        };

        let mut c_scale = 1.0_f64;
        let mut last_stress_mpa = 0.0_f64;
        let mut last_ks_mpa = 0.0_f64;
        let mut last_vm_cell = vec![0.0; n_cells];
        let dg0_dcell = vec![1.0 / (n_cells as f64 * vol_frac); n_cells];

        for it in 0..max_iter {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            if let Some(cb) = progress {
                cb(it as f64 / max_iter as f64, "Stress-constrained MMA iteration");
            }
            let x_tilde = cone.forward(&x);
            let proj = HeavisideProjection::new(beta_sched.beta_at(it), 0.5)?;
            rho_phys_cell = proj.forward(&x_tilde);
            let rho_tri = expand_cells_to_tris(&rho_phys_cell);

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
            obj_hist.push(comb.compliance);
            last_stress_mpa = comb.max_stress_pa * 1e-6;
            last_ks_mpa = comb.aggregated_stress_pa * 1e-6;
            for c in 0..n_cells {
                last_vm_cell[c] = comb.elem_von_mises_pa[2 * c]
                    .max(comb.elem_von_mises_pa[2 * c + 1])
                    * 1e-6;
            }
            if snap_iters.contains(&it) && morph_steps.last().is_none_or(|(id, _, _)| *id != it) {
                let vf_it = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
                let snap_it = make_solid_snap(
                    &rho_phys_cell,
                    Some(("von_mises_mpa", &last_vm_cell)),
                    BTreeMap::from([
                        ("max_von_mises_mpa".into(), last_stress_mpa),
                        ("ks_von_mises_mpa".into(), last_ks_mpa),
                        ("volume_fraction".into(), vf_it),
                    ]),
                );
                morph_steps.push((it, comb.compliance, snap_it));
            }

            let f0 = comb.compliance / c_scale;
            let df0_dcell: Vec<f64> = reduce_tris_to_cells(&comb.d_compliance_d_rho)
                .into_iter()
                .map(|v| v / c_scale)
                .collect();
            let df0_dx = cone.backward(&proj.backward(&x_tilde, &df0_dcell));

            let vf_cur = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
            let g0 = vf_cur / vol_frac - 1.0;
            let dg0_dx = cone.backward(&proj.backward(&x_tilde, &dg0_dcell));

            let g1 = comb.aggregated_stress_pa / sigma_allow_pa - 1.0;
            let dg1_dcell: Vec<f64> = reduce_tris_to_cells(&comb.d_stress_d_rho)
                .into_iter()
                .map(|v| v / sigma_allow_pa)
                .collect();
            let dg1_dx = cone.backward(&proj.backward(&x_tilde, &dg1_dcell));

            let x_new = mma.step(&x, f0, &df0_dx, &[g0, g1], &[dg0_dx, dg1_dx])?;
            let chg = x_new
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            x = x_new;
            if it > 10 && chg < 1e-3 && g0 <= 1e-3 && g1 <= 1e-3 {
                break;
            }
        }

        let vf_end = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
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
        secondary_field_name = Some(("2D von Mises stress".into(), "MPa".into(), col_to_row_major(nx, ny, &last_vm_cell)));
    } else if prob_str.contains("AM Overhang") {
        obj_label = "compliance";
        obj_unit = "J";
        let e0 = 200.0e9;
        let nu = 0.30;
        let ws = SolidFemWorkspace::new_elastic_only(&mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp {
            p: 3.0,
            e0,
            e_min: 1e-9 * e0,
        };
        let am_filter = LangelaarAmFilter::new_2d(nx, ny, BuildDirection::PosY)?;
        let mut fixed = Vec::new();
        for iy in 0..=ny {
            let n = nid(0, iy);
            fixed.push((2 * n, 0.0));
            fixed.push((2 * n + 1, 0.0));
        }
        let mut loads = vec![0.0; ws.ndof()];
        loads[2 * nid(nx, ny / 2) + 1] = -2000.0;

        let mut mma_cfg = MmaConfig::new(n_cells, 1);
        mma_cfg.move_limit = 0.20;
        let mut mma = MmaSolver::new(mma_cfg)?;
        let mut c_scale = 1.0_f64;
        let mut last_am_diff = 0.0_f64;
        let dg0_dxi = vec![1.0 / (n_cells as f64 * vol_frac); n_cells];

        for it in 0..max_iter {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            if let Some(cb) = progress {
                cb(it as f64 / max_iter as f64, "Langelaar AM overhang MMA iteration");
            }
            let x_tilde = cone.forward(&x);
            let (xi_cell, am_state) = am_filter.forward_with_state(&x_tilde);
            rho_phys_cell = xi_cell;
            let rho_tri = expand_cells_to_tris(&rho_phys_cell);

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
            obj_hist.push(comp_res.compliance);
            last_am_diff = x_tilde
                .iter()
                .zip(&rho_phys_cell)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / n_cells as f64;
            if snap_iters.contains(&it) && morph_steps.last().is_none_or(|(id, _, _)| *id != it) {
                let vf_it = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
                let snap_it = make_solid_snap(
                    &rho_phys_cell,
                    None,
                    BTreeMap::from([
                        ("volume_fraction".into(), vf_it),
                        ("am_filter_mean_shift".into(), last_am_diff),
                    ]),
                );
                morph_steps.push((it, comp_res.compliance, snap_it));
            }

            let f0 = comp_res.compliance / c_scale;
            let df0_dxi: Vec<f64> = reduce_tris_to_cells(&dc_dtri)
                .into_iter()
                .map(|v| v / c_scale)
                .collect();
            let df0_dx = cone.backward(&am_filter.backward_with_state(&am_state, &df0_dxi));

            let vf_cur = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
            let g0 = vf_cur / vol_frac - 1.0;
            let dg0_dx = cone.backward(&am_filter.backward_with_state(&am_state, &dg0_dxi));

            let x_new = mma.step(&x, f0, &df0_dx, &[g0], &[dg0_dx])?;
            let chg = x_new
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            x = x_new;
            if it > 10 && chg < 1e-3 && g0 <= 1e-3 {
                break;
            }
        }
        let vf_end = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
        constraints_final.push(ConstraintMargin::le("printed_volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("volume_fraction".into(), vf_end);
        extra_metrics.insert("am_filter_mean_shift".into(), last_am_diff);
    } else if prob_str.contains("Compliant") {
        obj_label = "output_displacement";
        obj_unit = "m";
        let e0 = 3.0e9;
        let nu = 0.30;
        let ws = SolidFemWorkspace::new_elastic_only(&mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp {
            p: 3.0,
            e0,
            e_min: 1e-9 * e0,
        };
        let mut fixed = Vec::new();
        // Bottom symmetry plane: u_y = 0
        for ix in 0..=nx {
            fixed.push((2 * nid(ix, 0) + 1, 0.0));
        }
        // Top-left support corner clamped
        for iy in ny.saturating_sub(1)..=ny {
            let n = nid(0, iy);
            fixed.push((2 * n, 0.0));
            fixed.push((2 * n + 1, 0.0));
        }
        let dof_in = 2 * nid(0, 0);
        let dof_out = 2 * nid(nx, 0);
        let mut f_in = vec![0.0; ws.ndof()];
        f_in[dof_in] = 1.0;
        let mut l_out = vec![0.0; ws.ndof()];
        l_out[dof_out] = 1.0;
        let springs = [
            PortSpring {
                dof: dof_in,
                stiffness: 0.1 * e0 * thickness,
            },
            PortSpring {
                dof: dof_out,
                stiffness: 0.02 * e0 * thickness,
            },
        ];

        let triplet = RobustTriplet::new(0.65, 0.50, 0.35)?;
        let beta_sched = BetaSchedule {
            beta_init: 1.0,
            beta_max: 6.0,
            factor: 2.0,
            step_iters: (max_iter / 3).max(8),
            start_iter: (max_iter / 3).max(8),
        };
        let mut mma_cfg = MmaConfig::new(n_cells, 1);
        mma_cfg.move_limit = 0.15;
        let mut mma = MmaSolver::new(mma_cfg)?;

        let mut u_scale = 1.0_f64;
        let mut last_u_out = 0.0_f64;
        let mut last_vf_dil = vol_frac;
        let mut cache_e = cache;
        let mut cache_i = SolidSolverCache::default();
        let mut cache_d = SolidSolverCache::default();
        let zeros = vec![0.0; n_cells];
        let dg0_d = vec![1.0 / (n_cells as f64 * vol_frac); n_cells];

        let eval_field = |rho_c: &[f64], cache: &mut SolidSolverCache| -> Result<(f64, Vec<f64>), String> {
            let rho_tri = expand_cells_to_tris(rho_c);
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
            Ok((r.u_out, reduce_tris_to_cells(&du_dtri)))
        };

        for it in 0..max_iter {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            if let Some(cb) = progress {
                cb(it as f64 / max_iter as f64, "Compliant force inverter MMA iteration");
            }
            let x_tilde = cone.forward(&x);
            let beta = beta_sched.beta_at(it);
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
            let (u_e, g_e) = res_e?;
            let (u_i, g_i) = res_i?;
            let (u_d, g_d) = res_d?;

            // Minimize robust average u_out (< 0 means force/motion inversion to the left)
            let u_comb = 0.4 * u_e + 0.4 * u_i + 0.2 * u_d;
            if it == 0 {
                u_scale = u_i.abs().max(1e-9);
            }
            rho_phys_cell = rho_i;
            last_u_out = u_i;
            obj_hist.push(u_i);
            if snap_iters.contains(&it) && morph_steps.last().is_none_or(|(id, _, _)| *id != it) {
                let vf_it = rho_d.iter().sum::<f64>() / n_cells as f64;
                let snap_it = make_solid_snap(
                    &rho_phys_cell,
                    None,
                    BTreeMap::from([
                        ("output_displacement_m".into(), last_u_out),
                        ("dilated_volume_fraction".into(), vf_it),
                    ]),
                );
                morph_steps.push((it, u_i, snap_it));
            }

            let df_e: Vec<f64> = g_e.into_iter().map(|v| 0.4 * v / u_scale).collect();
            let df_i: Vec<f64> = g_i.into_iter().map(|v| 0.4 * v / u_scale).collect();
            let df_d: Vec<f64> = g_d.into_iter().map(|v| 0.2 * v / u_scale).collect();
            let df0_dx = cone.backward(&triplet.backward(beta, &x_tilde, &df_e, &df_i, &df_d));

            last_vf_dil = rho_d.iter().sum::<f64>() / n_cells as f64;
            let g0 = last_vf_dil / vol_frac - 1.0;
            let dg0_dx = cone.backward(&triplet.backward(beta, &x_tilde, &zeros, &zeros, &dg0_d));

            let x_new = mma.step(&x, u_comb / u_scale, &df0_dx, &[g0], &[dg0_dx])?;
            let chg = x_new
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            x = x_new;
            if it > 10 && chg < 1e-3 && g0 <= 1e-3 {
                break;
            }
        }
        constraints_final.push(ConstraintMargin::le(
            "dilated_volume_fraction",
            last_vf_dil,
            vol_frac,
            "-",
        ));
        extra_metrics.insert("output_displacement_m".into(), last_u_out);
        extra_metrics.insert("dilated_volume_fraction".into(), last_vf_dil);
    } else if prob_str.contains("Modal") {
        obj_label = "fundamental_freq_hz";
        obj_unit = "Hz";
        let e0 = 70.0e9;
        let nu = 0.33;
        let rho0 = 2700.0;
        let ws = SolidFemWorkspace::new(&mesh, nu, PlaneKind::Stress, thickness, 0.0)?;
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
        let mut fixed = Vec::new();
        for iy in 0..=ny {
            let n = nid(0, iy);
            fixed.push((2 * n, 0.0));
            fixed.push((2 * n + 1, 0.0));
        }
        let tip_mass = 0.25 * rho0 * lx * ly * thickness;
        let extra_masses = [(nid(nx, ny / 2), tip_mass)];

        let mut mma_cfg = MmaConfig::new(n_cells, 1);
        mma_cfg.move_limit = 0.15;
        let mut mma = MmaSolver::new(mma_cfg)?;
        let mut lam_scale = 1.0_f64;
        let mut last_f1 = 0.0_f64;
        let mut last_f2 = 0.0_f64;
        let dg0_dx = cone.backward(&vec![1.0 / (n_cells as f64 * vol_frac); n_cells]);

        for it in 0..max_iter {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            if let Some(cb) = progress {
                cb(it as f64 / max_iter as f64, "Modal eigenfrequency MMA iteration");
            }
            rho_phys_cell = cone.forward(&x);
            let rho_tri = expand_cells_to_tris(&rho_phys_cell);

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
            obj_hist.push(last_f1);
            if snap_iters.contains(&it) && morph_steps.last().is_none_or(|(id, _, _)| *id != it) {
                let vf_it = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
                let snap_it = make_solid_snap(
                    &rho_phys_cell,
                    None,
                    BTreeMap::from([
                        ("f1_hz".into(), last_f1),
                        ("f2_hz".into(), last_f2),
                        ("volume_fraction".into(), vf_it),
                    ]),
                );
                morph_steps.push((it, last_f1, snap_it));
            }

            // Maximize ks_omega2 -> minimize -ks_omega2 / lam_scale
            let f0 = -mres.ks_omega2 / lam_scale;
            let df0_dcell: Vec<f64> = reduce_tris_to_cells(&mres.d_ks_omega2_d_rho)
                .into_iter()
                .map(|v| -v / lam_scale)
                .collect();
            let df0_dx = cone.backward(&df0_dcell);

            let vf_cur = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
            let g0 = vf_cur / vol_frac - 1.0;

            let x_new = mma.step(&x, f0, &df0_dx, &[g0], std::slice::from_ref(&dg0_dx))?;
            let chg = x_new
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            x = x_new;
            if it > 10 && chg < 1e-3 && g0 <= 1e-3 {
                break;
            }
        }
        let vf_end = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
        constraints_final.push(ConstraintMargin::le("volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("f1_hz".into(), last_f1);
        extra_metrics.insert("f2_hz".into(), last_f2);
        extra_metrics.insert("volume_fraction".into(), vf_end);
    } else {
        // Thermal Heat Spreader 2D: solve for temperature rise dT = T - T_sink (Dirichlet dT = 0)
        // so thermal_compliance = q^T (T - T_sink) measures pure conductive thermal resistance
        // without the constant Q * T_sink offset; add +T_sink when reporting absolute temperatures.
        const T_SINK_K: f64 = 300.0;
        obj_label = "thermal_compliance";
        obj_unit = "W*K";
        let ws = SolidFemWorkspace::new(&mesh, 0.30, PlaneKind::Stress, thickness, 0.0)?;
        let cond = ConductivityInterpolation::Simp {
            p: 3.0,
            k0: 200.0,
            k_min: 0.2,
        };
        let mut fixed_temps = Vec::new();
        for iy in 0..=ny {
            let y = iy as f64 * dy;
            if y >= 0.4 * ly && y <= 0.6 * ly {
                fixed_temps.push((nid(0, iy), 0.0));
            }
        }
        if fixed_temps.is_empty() {
            fixed_temps.push((nid(0, ny / 2), 0.0));
        }
        let nodal_q = vec![0.0; ws.n_nodes];
        let elem_q = vec![(2.0e5_f64, 0.0_f64); ws.n_elems];

        let mut mma_cfg = MmaConfig::new(n_cells, 1);
        mma_cfg.move_limit = 0.20;
        let mut mma = MmaSolver::new(mma_cfg)?;
        let mut ct_scale = 1.0_f64;
        let mut last_tmax = T_SINK_K;
        let mut last_temp_cell = vec![T_SINK_K; n_cells];
        let dg0_dx = cone.backward(&vec![1.0 / (n_cells as f64 * vol_frac); n_cells]);

        for it in 0..max_iter {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            if let Some(cb) = progress {
                cb(it as f64 / max_iter as f64, "Thermal heat spreader MMA iteration");
            }
            rho_phys_cell = cone.forward(&x);
            let rho_tri = expand_cells_to_tris(&rho_phys_cell);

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
            obj_hist.push(tres.thermal_compliance);
            last_tmax = T_SINK_K + tres.max_temp_k;
            for ix in 0..nx {
                for iy in 0..ny {
                    let dt_avg = 0.25
                        * (tres.temperatures[nid(ix, iy)]
                            + tres.temperatures[nid(ix + 1, iy)]
                            + tres.temperatures[nid(ix + 1, iy + 1)]
                            + tres.temperatures[nid(ix, iy + 1)]);
                    last_temp_cell[ix * ny + iy] = T_SINK_K + dt_avg;
                }
            }
            if snap_iters.contains(&it) && morph_steps.last().is_none_or(|(id, _, _)| *id != it) {
                let vf_it = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
                let snap_it = make_solid_snap(
                    &rho_phys_cell,
                    Some(("temperature_k", &last_temp_cell)),
                    BTreeMap::from([
                        ("max_temp_k".into(), last_tmax),
                        ("volume_fraction".into(), vf_it),
                    ]),
                );
                morph_steps.push((it, tres.thermal_compliance, snap_it));
            }

            let f0 = tres.thermal_compliance / ct_scale;
            let df0_dcell: Vec<f64> = reduce_tris_to_cells(&tres.d_compliance_d_rho)
                .into_iter()
                .map(|v| v / ct_scale)
                .collect();
            let df0_dx = cone.backward(&df0_dcell);

            let vf_cur = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
            let g0 = vf_cur / vol_frac - 1.0;

            let x_new = mma.step(&x, f0, &df0_dx, &[g0], std::slice::from_ref(&dg0_dx))?;
            let chg = x_new
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            x = x_new;
            if it > 10 && chg < 1e-3 && g0 <= 1e-3 {
                break;
            }
        }
        let vf_end = rho_phys_cell.iter().sum::<f64>() / n_cells as f64;
        constraints_final.push(ConstraintMargin::le("volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("max_temp_k".into(), last_tmax);
        extra_metrics.insert("volume_fraction".into(), vf_end);
        secondary_field_name = Some((
            "2D temperature field".into(),
            "K".into(),
            col_to_row_major(nx, ny, &last_temp_cell),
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

    let rho_rm = col_to_row_major(nx, ny, &rho_phys_cell);
    let contours_final =
        extract_density_contours_2d(bbox, nx, ny, &rho_phys_cell, 0.5, region_name);
    let mut overlays = BTreeMap::new();
    if let Some((sec_name, sec_unit, sec_rm)) = secondary_field_name {
        if let Some(f_sec) = grid_row_major_to_field(comp, sec_name.clone(), sec_unit, bbox, nx, ny, &sec_rm, vec![]) {
            res.fields.push(f_sec);
        }
        let ov_key = if sec_name.contains("stress") {
            "von_mises_mpa".to_string()
        } else if sec_name.contains("temperature") {
            "temperature_k".to_string()
        } else {
            sec_name
        };
        overlays.insert(ov_key, sec_rm);
    }

    let snap = TopologySnapshot {
        bbox_2d: bbox,
        grid_nx: nx,
        grid_ny: ny,
        primary_field: rho_rm,
        primary_label: "physical_density".into(),
        overlay_fields: overlays,
        contours: contours_final,
        summary_metrics: extra_metrics.clone(),
        mesh_3d: None,
    };
    if let Some(f_rho) = snapshot_to_field(comp, "2D density field", "-", &snap, false) {
        res.fields.push(f_rho);
    }

    let final_iter_id = obj_hist.len().max(1);
    if morph_steps.last().is_some_and(|(id, _, _)| *id == final_iter_id) {
        morph_steps.pop();
    }
    morph_steps.push((final_iter_id, final_obj, snap));

    let minimize_obj = !prob_str.contains("Modal");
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

    if prob_str.starts_with("RF ") {
        let mut prob = if prob_str.contains("Mode Converter") {
            RfTopOptProblem::wr90_mode_converter(&[15.0e9], 1, 2)
        } else if prob_str.contains("Dielectric Bend") {
            let f_1550nm = 299_792_458.0 / 1.55e-6;
            RfTopOptProblem::dielectric_bend_90(&[f_1550nm], 12.0)
        } else {
            RfTopOptProblem::wr90_bandpass_filter(&[10.0e9], &[8.2e9, 11.5e9])
        };

        if prob_str.contains("Dielectric Bend") {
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
        prob.opt.beta_schedule = BetaSchedule {
            beta_init: 1.0,
            beta_max: 16.0,
            factor: 2.0,
            step_iters: (max_iter / 3).max(5),
            start_iter: (max_iter / 3).max(4),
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

        // Reconstruct initial & final physical 2D relative permittivity grids (row-major: iy * nx_phys + ix)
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
        let mut eps_init_grid = base_eps.clone();
        let mut eps_grid = base_eps;
        for (&(ix_tot, iy_tot), &rho) in sol.design_elem_indices.iter().zip(&sol.physical_rho) {
            if ix_tot >= prob.pml_x_cells && iy_tot >= prob.pml_y_cells {
                let ix = ix_tot - prob.pml_x_cells;
                let iy = iy_tot - prob.pml_y_cells;
                if ix < nx_p && iy < ny_p {
                    eps_init_grid[iy * nx_p + ix] =
                        prob.eps_void + prob.opt.init_rho * (prob.eps_solid - prob.eps_void);
                    eps_grid[iy * nx_p + ix] = prob.eps_void + rho * (prob.eps_solid - prob.eps_void);
                }
            }
        }
        let bbox = ([0.0, 0.0], [prob.length, prob.width]);
        let iso_eps = 0.5 * (prob.eps_void + prob.eps_solid);
        let init_eps_col = row_to_col_major(nx_p, ny_p, &eps_init_grid);
        let final_eps_col = row_to_col_major(nx_p, ny_p, &eps_grid);
        let init_contours = extract_density_contours_2d(
            bbox,
            nx_p,
            ny_p,
            &init_eps_col,
            iso_eps,
            "dielectric_structure",
        );
        let final_contours = extract_density_contours_2d(
            bbox,
            nx_p,
            ny_p,
            &final_eps_col,
            iso_eps,
            "dielectric_structure",
        );

        let mut overlays = BTreeMap::new();
        let nny_tot = sol.ny_total + 1;
        if !sol.field.is_empty() && sol.field.len() == (sol.nx_total + 1) * nny_tot {
            let mut emag = vec![0.0_f64; nx_p * ny_p];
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
                    }
                }
            }
            overlays.insert("field_mag".into(), emag);
        }

        let init_snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx_p,
            grid_ny: ny_p,
            primary_field: eps_init_grid,
            primary_label: "eps_r".into(),
            overlay_fields: BTreeMap::new(),
            contours: init_contours,
            summary_metrics: BTreeMap::from([
                ("final_s21_sq".into(), init_s21_sq),
                ("final_s11_sq".into(), init_s11_sq),
                ("volume_fraction".into(), prob.opt.init_rho),
            ]),
            mesh_3d: None,
        };
        let snap = TopologySnapshot {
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
            mesh_3d: None,
        };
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
        let morph_steps = vec![
            (0usize, init_obj, init_snap),
            (sol.iterations.max(1), sol.objective, snap),
        ];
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
        prob.opt.beta_schedule = BetaSchedule {
            beta_init: 1.0,
            beta_max: 16.0,
            factor: 2.0,
            step_iters: (max_iter / 3).max(5),
            start_iter: (max_iter / 3).max(4),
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

        let mut rho_init_grid = vec![0.0_f64; nx * ny];
        let mut rho_grid = vec![0.0_f64; nx * ny];
        for (&(ix_tot, iy_tot), &rho) in sol.design_elem_indices.iter().zip(&sol.physical_rho) {
            if ix_tot >= prob.pml_cells {
                let ix = ix_tot - prob.pml_cells;
                let iy = iy_tot;
                if ix < nx && iy < ny {
                    rho_init_grid[iy * nx + ix] = prob.opt.init_rho;
                    rho_grid[iy * nx + ix] = rho;
                }
            }
        }
        let bbox = ([0.0, 0.0], [prob.length, prob.height]);
        let init_col = row_to_col_major(nx, ny, &rho_init_grid);
        let final_col = row_to_col_major(nx, ny, &rho_grid);
        let init_contours =
            extract_density_contours_2d(bbox, nx, ny, &init_col, 0.5, "acoustic_obstacle");
        let final_contours =
            extract_density_contours_2d(bbox, nx, ny, &final_col, 0.5, "acoustic_obstacle");

        let mut overlays = BTreeMap::new();
        let nny_tot = sol.ny_total + 1;
        if !sol.field.is_empty() && sol.field.len() == (sol.nx_total + 1) * nny_tot {
            let mut pmag = vec![0.0_f64; nx * ny];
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
                    }
                }
            }
            overlays.insert("pressure_mag".into(), pmag);
        }

        let init_snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: rho_init_grid,
            primary_label: "solid_density".into(),
            overlay_fields: BTreeMap::new(),
            contours: init_contours,
            summary_metrics: BTreeMap::from([("volume_fraction".into(), prob.opt.init_rho)]),
            mesh_3d: None,
        };
        let snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: rho_grid,
            primary_label: "solid_density".into(),
            overlay_fields: overlays,
            contours: final_contours,
            summary_metrics: summary.clone(),
            mesh_3d: None,
        };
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
        let morph_steps = vec![
            (0usize, init_obj, init_snap),
            (sol.iterations.max(1), sol.objective, snap),
        ];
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

/// Runs every standalone `omp::topopt` analysis component in `project`.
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
