//! Additive manufacturing, induction heat-treatment, and 3D welding simulation solvers & components.
//!
//! Modules:
//! * [`lpbf_inherent_strain`]: 2D Q4/Q8 and 3D Hex8 layer-by-layer inherent-strain FEM, sacrificial
//!   support release, recoater-blade interference check, and geometric pre-distortion compensation.
//! * [`induction_quench`]: Coupled 1D/2D axisymmetric electromagnetic skin-depth eddy heating across
//!   the Curie transition + spray quenching + Koistinen–Marburger martensite & hardness prediction.
//! * [`weld_birth`]: Pure-Rust 3D Tet4/Hex8 staggered thermal + J2 elastoplastic FEM with moving
//!   Goldak double-ellipsoid / Gaussian surface sources, phase-change enthalpy, quiet element birth
//!   and solidification strain reset, $t_{8/5}$, fusion geometry, arc-loss detection, and
//!   Rosenthal / Eagar–Tsai process-window mapping.
//!
//! Model-map component definitions (`defs()`), validation (`validate()`), and standalone runner
//! (`run_am_components()`) cover: `weld_process`, `am_lpbf`, `am_quench`, and `heat_source_moving`.

pub mod induction_quench;
pub mod lpbf_inherent_strain;
pub mod weld_birth;

pub use induction_quench::{
    CurieMaterial, InductionQuenchConfig, InductionQuenchResult, InductionQuenchSolver,
    koistinen_marburger, skin_depth,
};
pub use lpbf_inherent_strain::{
    CompensationStep, InherentStrain, Lpbf2dResult, Lpbf2dSolver, Lpbf3dMesh, Lpbf3dResult,
    Lpbf3dSolver, LpbfMaterial, RecoaterClearanceReport,
};
pub use weld_birth::{
    ProcessRegime, ProcessWindowCell, TorchState, WeldBirthSolver, WeldBondedInterface,
    WeldElemKind, WeldElems, WeldHeatSource, WeldHeatSourceKind, WeldHistoryPoint,
    WeldMaterial, WeldMesh3d, WeldProcessConfig, WeldProcessResult, WeldSnapshot,
    WeldWaypoint, eagar_tsai_3d_temperature, j2_radial_return, process_window_map,
    rosenthal_3d_t85, rosenthal_3d_temperature,
};
use weld_birth::weld_mesh_surface;

use crate::assemble::P;
use crate::library::{
    Cat, CompDef, Dim, Domain, Physics, Side, boolean, choice, func, int, interface, num, text,
    vec3,
};
use crate::model::{Component, FnSpec, Project};
use crate::pde::solid::mat::PlaneKind;
use crate::pde::solid::mesh2d::{ElemKind, Mesh2d};
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain, STOPPED};
use crate::validate::{Issue, analysis_map};
use crate::wbm_link::FieldResult;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

pub const WELD_PROCESS: &str = "weld_process";
pub const AM_LPBF: &str = "am_lpbf";
pub const AM_QUENCH: &str = "am_quench";
pub const HEAT_SOURCE_MOVING: &str = "heat_source_moving";

/// All AM and welding component kinds.
pub const KINDS: &[&str] = &[WELD_PROCESS, AM_LPBF, AM_QUENCH, HEAT_SOURCE_MOVING];

const WELD_MATERIALS: &[&str] = &[
    "S355 structural steel",
    "316L stainless steel",
    "Ti-6Al-4V",
    "Inconel 718",
    "Al 6061",
];
const WELD_ELEMS: &[&str] = &["Hex8", "Tet4"];
const HEAT_MODELS: &[&str] = &["Goldak double-ellipsoid", "Gaussian surface"];
const WELD_CLAMPS: &[&str] = &["Cantilever (x=0 fixed)", "Ends clamped", "Four corners pinned"];

const LPBF_MATERIALS: &[&str] = &["Ti-6Al-4V", "Inconel 718", "316L Stainless Steel", "AlSi10Mg"];
const LPBF_DIMS: &[&str] = &["3D Hex8", "2D Plane strain", "2D Plane stress"];
const LPBF_SPECIMENS: &[&str] = &["Cantilever overhang", "Solid prism"];

const QUENCH_STEELS: &[&str] = &["AISI 1045", "AISI 4140", "AISI 52100"];

pub fn is_am(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_am(p: &Project) -> bool {
    p.components.iter().any(|c| is_am(&c.kind))
}

/// Whether the model contains any self-contained AM/welding process component (`weld_process`,
/// `am_lpbf`, `am_quench`) that runs via the Rust AM solver even when paired with Chrono bodies.
pub fn has_standalone_am(p: &Project) -> bool {
    p.components.iter().any(|c| matches!(c.kind.as_str(), WELD_PROCESS | AM_LPBF | AM_QUENCH))
}

/// Whether the model is driven exclusively by AM / welding components (either standalone or with
/// workpiece FE parts, moving heat sources, supports, thermal BCs, and magnetic coils wired to
/// `weld_process` / `am_lpbf` / `am_quench` on the model map, with no unrelated Chrono bodies).
pub fn am_only(p: &Project) -> bool {
    if has_standalone_am(p) {
        analysis_map::is_dedicated_family_only(p, analysis_map::is_am_analysis_comp)
    } else {
        has_am(p) && p.components.iter().all(|c| is_am(&c.kind))
    }
}

/// Physics groups shown in the library panel.
pub fn physics(kind: &str) -> Vec<Physics> {
    match kind {
        WELD_PROCESS => vec![Physics::Thermal, Physics::Mechanics],
        AM_LPBF => vec![Physics::Mechanics],
        AM_QUENCH => vec![Physics::Magnetic, Physics::Thermal, Physics::Mechanics],
        HEAT_SOURCE_MOVING => vec![Physics::Thermal],
        _ => vec![Physics::Mechanics],
    }
}

/// Model-reference notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        WELD_PROCESS => "3D staggered thermo-elastoplastic welding process simulation with quiet element birth.\n\n\
- Heat source: moving 3D Goldak (1984) double-ellipsoid or Gaussian surface source along a piecewise-linear 3D path (supporting arc-loss power drops and interpass pauses).\n\
- Thermal step: temperature-dependent k(T) and cp(T), smooth enthalpy latent heat L_f across [T_solidus, T_liquidus], free-surface convection and Stefan-Boltzmann radiation.\n\
- Mechanical step: 3D small-strain J2 radial-return elastoplasticity (E(T), sigma_y(T), alpha(T), linear isotropic hardening H) with solidification thermal-strain reset at T_solidus.\n\
- Outputs: T_max, T_weld, melt_length (and unmelted arc-loss gap), t_85 cooling time, fusion depth/width, distortion, von Mises stress, and full 3D nodal FE fields.",
        AM_LPBF => "Layer-by-layer LPBF additive manufacturing inherent-strain FEM solver (Keller & Ploshikhin 2014; Liang et al. 2018).\n\n\
- Activation: incremental layer-by-layer element birth with anisotropic inherent plastic strain, followed by sacrificial support removal (springback).\n\
- Diagnostics: per-layer upward curl vs. powder-layer thickness for recoater-blade collision screening, plus iterative fixed-point pre-distortion compensation.",
        AM_QUENCH => "Coupled axisymmetric induction heating and spray quench heat-treatment solver.\n\n\
- Electromagnetics & Curie shift: skin-depth attenuation delta(T, H) dropping permeability sharply above T_Curie, shifting eddy heating inward.\n\
- Phase transformation: austenitization above Ac1/Ac3 followed by Koistinen-Marburger (1959) martensite transformation and Blondeau (1975) HV/HRC hardness.",
        HEAT_SOURCE_MOVING => "Moving 3D Goldak double-ellipsoid / Gaussian surface welding or laser heat source.\n\n\
- Wire to a thermal FE part as a spatially tracked heat load, or run standalone for Rosenthal (1946) / Eagar-Tsai (1983) single-bead thermal window sizing.",
        _ => "",
    }
}

/// Library component definitions for `weld_process`, `am_lpbf`, `am_quench`, and `heat_source_moving`.
pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: WELD_PROCESS,
            name: "3D Welding Process (Element Birth)",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[],
            icon: "⚡",
            chrono: "AM & Welding solver: 3D staggered Goldak + element-birth J2 FEM",
            description: "Staggered 3D Tet4/Hex8 moving Goldak/Gaussian thermal + quiet element-birth J2 thermo-elastoplastic welding solver. Wire 'part' to the workpiece fe_solid (with its fixed_support, heat_source_moving, and convection_bc/temperature_bc) and 'thermal' to thermal boundary/sink items on the model map (also runs standalone). Reports T_max, T_weld, t_85, melt_length, fusion depth/width, distortion, residual stress, and 3D node fields.",
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("thermal", Domain::Heat, false, Side::Bottom),
            ],
            params: vec![
                choice("material", "Alloy", "Material", WELD_MATERIALS, WELD_MATERIALS[0])
                    .help("Alloy preset supplying temperature-dependent thermal conductivity k(T), specific heat cp(T), latent heat, Young's modulus E(T), yield strength, and thermal expansion."),
                choice("elem_kind", "Element type", "Mesh", WELD_ELEMS, WELD_ELEMS[0])
                    .help("3D finite-element topology for the weld plate mesh: structured Hex8 bricks (supports quiet bead birth) or Tet4 tetrahedra."),
                num("length", "Plate length (x)", "Mesh", "m", 0.080)
                    .help("Workpiece plate length along the x welding travel direction [m]. Overridden by a wired FE part's bounding box when not parameter-driven."),
                num("width", "Plate width (y)", "Mesh", "m", 0.040)
                    .help("Workpiece plate width transverse to the weld seam along y [m]. Overridden by a wired FE part's bounding box when not parameter-driven."),
                num("thickness", "Plate thickness (z)", "Mesh", "m", 0.006)
                    .help("Workpiece plate thickness along z [m]. Overridden by a wired FE part's bounding box when not parameter-driven."),
                boolean("bead_birth", "Quiet bead birth", "Mesh", true).help("Deposit weld-bead elements sequentially behind the torch with solidification strain reset at T_solidus"),
                num("bead_width", "Bead width", "Mesh", "m", 0.006).when("bead_birth", &["true"])
                    .help("Transverse width of the deposited weld reinforcement bead [m] when quiet bead birth is enabled on Hex8 meshes."),
                num("bead_height", "Bead height", "Mesh", "m", 0.002).when("bead_birth", &["true"])
                    .help("Crown height of the deposited weld bead above the base plate [m]; also sets the torch vertical reference position."),
                int("nx", "Elements along x", "Mesh", 16)
                    .help("Number of finite elements along the plate length x (clamped to 2..64). Finer resolution improves melt-pool and thermal-gradient accuracy."),
                int("ny", "Elements along y", "Mesh", 8)
                    .help("Number of finite elements across the plate width y (clamped to 2..32)."),
                int("nz", "Plate layers along z", "Mesh", 3)
                    .help("Number of finite-element layers through the base-plate thickness z (clamped to 1..16)."),
                choice("heat_model", "Heat source", "Source", HEAT_MODELS, HEAT_MODELS[0])
                    .help("Spatial heat-input distribution: volumetric Goldak (1984) double-ellipsoid or 2D Gaussian surface heat flux."),
                num("power", "Torch power Q", "Source", "W", 2400.0)
                    .help("Nominal gross arc or laser power Q [W] before absorptivity scaling (effective power is eta * Q)."),
                num("eta", "Absorptivity η", "Source", "-", 0.80)
                    .help("Process thermal efficiency / absorptivity eta in (0, 1] multiplying gross torch power (typically 0.7-0.85 for GMAW/GTAW, 0.3-0.7 for conduction-mode laser)."),
                num("speed", "Travel speed v", "Source", "m/s", 0.008)
                    .help("Torch travel speed v along the weld path [m/s]. Sets heat input per unit length (eta * Q / v) and cooling time t_85."),
                num("a", "Pool half-width b", "Source", "m", 0.003)
                    .help("Transverse half-width b of the Goldak double-ellipsoid melt pool [m], or the Gaussian surface beam radius [m]."),
                num("b", "Pool depth c", "Source", "m", 0.0025)
                    .help("Penetration depth semi-axis c of the Goldak double-ellipsoid heat source [m]."),
                num("c_f", "Front half-length a_f", "Source", "m", 0.002).when("heat_model", &HEAT_MODELS[..1])
                    .help("Front longitudinal semi-axis a_f of the Goldak double-ellipsoid ahead of the torch center [m]."),
                num("c_r", "Rear half-length a_r", "Source", "m", 0.006).when("heat_model", &HEAT_MODELS[..1])
                    .help("Rear longitudinal semi-axis a_r of the Goldak double-ellipsoid trailing the torch center [m] (typically 2-4 times a_f)."),
                num("f_f", "Front heat fraction f_f", "Source", "-", 0.6).when("heat_model", &HEAT_MODELS[..1]).help("Rear heat fraction f_r = 2 - f_f automatically satisfies f_f + f_r = 2"),
                boolean("arc_dropout", "Simulate arc-loss dropout", "Source", false)
                    .help("When enabled, zeroes torch power between the dropout start and end path fractions to test lack-of-fusion gap detection."),
                num("dropout_frac_start", "Dropout start fraction", "Source", "-", 0.40).when("arc_dropout", &["true"])
                    .help("Normalized weld-path fraction in [0.05, 0.90] where simulated arc power drops to zero."),
                num("dropout_frac_end", "Dropout end fraction", "Source", "-", 0.60).when("arc_dropout", &["true"])
                    .help("Normalized weld-path fraction in (start, 0.98] where simulated arc power resumes."),
                text("waypoints", "Custom waypoints (t,x,y,z,nx,ny,nz,P;...)", "Source", "").help("Optional semicolon-separated piecewise-linear torch waypoints (s, m, -, W)"),
                num("t_init", "Initial temperature", "Boundary & Time", "K", 293.15)
                    .help("Initial uniform plate and ambient preheat temperature [K]."),
                num("h_conv", "Air convection h", "Boundary & Time", "W/(m²·K)", 20.0)
                    .help("Free-surface convective heat transfer coefficient to ambient air [W/(m²·K)] applied on exposed plate faces."),
                num("h_fixture", "Bottom clamp heat sink h", "Boundary & Time", "W/(m²·K)", 250.0)
                    .help("Contact heat transfer coefficient to the backing plate or clamping fixture on the bottom face [W/(m²·K)]."),
                choice("clamp_mode", "Clamping restraint", "Boundary & Time", WELD_CLAMPS, WELD_CLAMPS[0])
                    .help("Mechanical fixture boundary condition restraining rigid-body motion and controlling welding distortion and residual stress."),
                num("t_cool", "Post-weld cooling time", "Boundary & Time", "s", 4.0)
                    .help("Additional cooling duration [s] simulated after the torch finishes its travel path so thermal contraction and residual stress develop."),
                num("dt", "Time step dt", "Boundary & Time", "s", 0.25)
                    .help("Implicit staggered thermo-mechanical time step [s] (clamped to 1e-3..10 s). Smaller steps resolve fast torch motion and solidification."),
                boolean("record_frames", "Store transient field frames", "Output", true)
                    .help("Save time-indexed 3D temperature, displacement, and von Mises stress snapshots for playback in the field viewer; disable to store only the final state."),
            ],
        },
        CompDef {
            kind: AM_LPBF,
            name: "LPBF Additive Build (Inherent Strain)",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[Dim::D2],
            icon: "▥",
            chrono: "AM & Welding solver: layer-birth inherent strain + pre-distortion compensation",
            description: "Layer-by-layer LPBF inherent-strain FEM with sacrificial support release, per-layer recoater-blade collision diagnostic, and iterative geometric pre-distortion compensation. Wire 'part' to the build-part fe_solid (with fixed_support) and 'thermal' to the build-plate temperature boundary on the model map (also runs standalone).",
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("thermal", Domain::Heat, false, Side::Bottom),
            ],
            params: vec![
                choice("material", "Alloy", "Material", LPBF_MATERIALS, LPBF_MATERIALS[0])
                    .help("Additive alloy preset providing elastic modulus E, Poisson's ratio, and CTE for the inherent-strain FEM build simulation."),
                choice("dim", "Formulation", "Model", LPBF_DIMS, LPBF_DIMS[0])
                    .help("Structural FEM dimensionality: full 3D Hex8 brick mesh or fast 2D Q4 plane-strain / plane-stress cross-section."),
                choice("specimen", "Geometry", "Model", LPBF_SPECIMENS, LPBF_SPECIMENS[0])
                    .help("Build specimen configuration: Cantilever overhang (benchmark for support-release springback) or Solid prism anchored across its full base."),
                num("length", "Part length L", "Geometry", "m", 0.040)
                    .help("Build part length along x [m]. Overridden by a wired FE part's bounding box when not parameter-driven."),
                num("width", "Part width W", "Geometry", "m", 0.008).when("dim", &LPBF_DIMS[..1])
                    .help("Build part width along y [m] (3D Hex8 formulation only)."),
                num("height", "Part height H", "Geometry", "m", 0.012)
                    .help("Total build height along the vertical build direction z [m]."),
                int("nx", "Elements along length", "Mesh", 16)
                    .help("Number of finite elements along the part length x (clamped to 4..64)."),
                int("ny", "Elements along width", "Mesh", 2).when("dim", &LPBF_DIMS[..1])
                    .help("Number of finite elements along the part width y in 3D Hex8 builds (clamped to 1..16)."),
                int("n_layers", "Activated build layers", "Mesh", 4)
                    .help("Number of lumped super-layers activated sequentially in the inherent-strain FEM build (clamped to 1..32)."),
                num("layer_thickness", "Physical powder layer thickness", "Process", "m", 4.0e-5).help("Used to screen upward curl against recoater blade clearance"),
                num("eps_xx", "Inherent strain ε*_xx", "Process", "-", -0.004)
                    .help("Calibrated inherent plastic strain component along the x scan/length axis [-]; negative values represent thermal shrinkage."),
                num("eps_yy", "Inherent strain ε*_yy", "Process", "-", -0.002)
                    .help("Calibrated inherent plastic strain component along the y transverse axis [-]; negative values represent thermal shrinkage."),
                num("eps_zz", "Inherent strain ε*_zz", "Process", "-", -0.001)
                    .help("Calibrated inherent plastic strain component along the vertical z build direction [-]."),
                boolean("release_supports", "Release sacrificial overhang supports", "Process", true).when("specimen", &LPBF_SPECIMENS[..1])
                    .help("Remove sacrificial support elements and vertical base restraints under the cantilever overhang after build completion to compute springback."),
                boolean("compensate", "Run pre-distortion compensation", "Compensation", true)
                    .help("Iteratively update the nominal CAD mesh in the opposite direction of predicted distortion so the built part springs back closer to target geometry."),
                int("comp_iters", "Compensation iterations", "Compensation", 4).when("compensate", &["true"])
                    .help("Maximum fixed-point pre-distortion compensation iterations (clamped to 1..12)."),
                num("comp_alpha", "Relaxation factor α", "Compensation", "-", 1.0).when("compensate", &["true"])
                    .help("Fixed-point update damping factor alpha in [0.1, 1.5] scaling each geometry compensation step (1.0 = full negative-displacement update)."),
            ],
        },
        CompDef {
            kind: AM_QUENCH,
            name: "Induction Hardening & Quench",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[Dim::D1, Dim::D2],
            icon: "🔥",
            chrono: "AM & Welding solver: induction skin heating + Koistinen-Marburger quench",
            description: "Coupled induction heating across the Curie temperature transition and spray-quench transformation solver predicting hardened case depth, martensite fraction, and HRC hardness. Wire 'part' to the shaft fe_solid, 'magnetic' to the induction coil/domain, and 'thermal' to spray-quench convection/temperature boundaries on the model map (also runs standalone).",
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("magnetic", Domain::Magnetic, false, Side::Top),
                interface("thermal", Domain::Heat, false, Side::Bottom),
            ],
            params: vec![
                choice("steel", "Steel grade", "Material", QUENCH_STEELS, QUENCH_STEELS[0])
                    .help("Hardening steel grade providing Curie temperature, electrical resistivity, Ac1/Ac3 austenitization temperatures, Ms martensite start, and hardness parameters."),
                num("radius", "Shaft outer radius R", "Geometry", "m", 0.020)
                    .help("Outer radius R of the cylindrical shaft [m]. Overridden by a wired cylindrical FE solid or body when not parameter-driven."),
                num("length", "Shaft length L", "Geometry", "m", 0.120)
                    .help("Axial length L of the cylindrical shaft [m], used for axial conduction and scanning-coil travel."),
                int("nr", "Radial shells", "Mesh", 50)
                    .help("Number of axisymmetric radial finite-volume shells from centerline to outer surface (clamped to 8..200); finer spacing resolves thin electromagnetic skin depths."),
                int("nz", "Axial slices (1=1D radial, >1=scanning coil)", "Mesh", 1)
                    .help("Number of axial slices along the shaft length (clamped to 1..80). Set to 1 for a fast 1D radial cross-section or > 1 for 2D axisymmetric scanning-coil heating."),
                num("freq_hz", "Induction frequency f", "Coil", "Hz", 25_000.0)
                    .help("Alternating induction coil frequency f [Hz] (minimum 50 Hz). Higher frequencies decrease electromagnetic skin depth delta and produce shallower hardened cases."),
                num("h_surface", "Surface magnetic field H_s", "Coil", "A/m", 1.8e5)
                    .help("Peak tangential magnetic field strength H_s imposed at the shaft outer surface under the coil [A/m]; induced eddy-current heating scales with H_s²."),
                num("coil_width", "Coil axial width", "Coil", "m", 0.020)
                    .help("Active axial width of the induction heating coil [m] over which H_s is applied in 2D axisymmetric (nz > 1) runs."),
                num("scan_speed", "Axial scan speed", "Coil", "m/s", 0.0)
                    .help("Axial traverse velocity of the induction coil along the shaft [m/s] (0 = stationary single-shot heating)."),
                boolean("nonlinear_bh", "Nonlinear B(H,T) saturation", "Coil", false)
                    .help("Enable field- and temperature-dependent ferromagnetic B(H, T) saturation permeability instead of a constant sub-Curie permeability."),
                num("t_heat", "Heating time", "Schedule", "s", 3.0)
                    .help("Duration of energized induction heating [s] before power is switched off and spray quenching begins."),
                num("t_quench", "Quench time", "Schedule", "s", 5.0)
                    .help("Duration of post-heating spray quenching [s] during which austenite transforms to martensite below Ms."),
                num("dt", "Time step dt", "Schedule", "s", 0.01)
                    .help("Time-integration step size [s] (clamped to 1e-4..1 s) for the coupled eddy-heating and cooling transient."),
                num("h_air", "Air convection h", "Cooling", "W/(m²·K)", 20.0)
                    .help("Surface convective heat transfer coefficient in ambient air during the induction heating stage [W/(m²·K)]."),
                num("h_quench", "Spray quench h", "Cooling", "W/(m²·K)", 8000.0)
                    .help("Surface convective heat transfer coefficient during spray quenching [W/(m²·K)] (typically 3000-15000 W/(m²·K) for water/polymer sprays)."),
                num("t_init", "Initial temperature", "Cooling", "K", 293.15)
                    .help("Initial uniform shaft temperature before induction heating begins [K]."),
                num("t_quench_fluid", "Quenchant temperature", "Cooling", "K", 293.15)
                    .help("Bulk temperature of the spray quench medium [K]."),
            ],
        },
        CompDef {
            kind: HEAT_SOURCE_MOVING,
            name: "Moving Weld/Laser Heat Source",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "🔦",
            chrono: "AM & Welding solver: moving Goldak / Gaussian heat source",
            description: "Moving 3D Goldak double-ellipsoid or Gaussian surface heat source along a piecewise-linear path. Wire to a thermal FE part in Chrono co-simulation or run standalone for Rosenthal/Eagar-Tsai sizing.",
            interfaces: vec![interface("region", Domain::Mech, false, Side::Right)],
            params: vec![
                choice("heat_model", "Heat source model", "Source", HEAT_MODELS, HEAT_MODELS[0])
                    .help("Spatial heat-input model: volumetric Goldak (1984) double-ellipsoid or 2D Gaussian surface flux."),
                func("power", "Torch power P(t)", "Source", "time [s]", "W", FnSpec::Const { v: 2400.0 })
                    .help("Time-varying gross torch or laser power P(t) [W] before absorptivity scaling (effective power is eta * P(t))."),
                num("eta", "Absorptivity η", "Source", "-", 0.80)
                    .help("Thermal efficiency / absorptivity eta in (0, 1] multiplying torch power P(t)."),
                num("speed", "Travel speed v", "Trajectory", "m/s", 0.008)
                    .help("Constant torch travel speed v [m/s] along the straight segment from start_pos to end_pos when custom waypoints are empty."),
                vec3("start_pos", "Start position", "Trajectory", "m", [0.010, 0.020, 0.006])
                    .help("Starting 3D coordinates (x, y, z) [m] of the torch path when custom waypoints are not provided."),
                vec3("end_pos", "End position", "Trajectory", "m", [0.070, 0.020, 0.006])
                    .help("Ending 3D coordinates (x, y, z) [m] of the torch path when custom waypoints are not provided."),
                vec3("up", "Torch normal (+up)", "Trajectory", "-", [0.0, 0.0, 1.0])
                    .help("Unit surface-normal vector pointing away from the workpiece (+up) to orient the melt-pool depth axis."),
                num("a", "Pool half-width b", "Goldak", "m", 0.003)
                    .help("Transverse half-width b of the Goldak double-ellipsoid [m], or beam radius [m] for the Gaussian surface model."),
                num("b", "Pool depth c", "Goldak", "m", 0.0025)
                    .help("Penetration depth semi-axis c of the Goldak double-ellipsoid [m]."),
                num("c_f", "Front half-length a_f", "Goldak", "m", 0.002).when("heat_model", &HEAT_MODELS[..1])
                    .help("Front longitudinal semi-axis a_f of the Goldak double-ellipsoid ahead of the torch [m]."),
                num("c_r", "Rear half-length a_r", "Goldak", "m", 0.006).when("heat_model", &HEAT_MODELS[..1])
                    .help("Rear longitudinal semi-axis a_r of the Goldak double-ellipsoid behind the torch [m]."),
                num("f_f", "Front heat fraction f_f", "Goldak", "-", 0.6).when("heat_model", &HEAT_MODELS[..1]).help("Rear heat fraction f_r = 2 - f_f"),
                text("waypoints", "Optional waypoints (t,x,y,z,nx,ny,nz,P;...)", "Trajectory", "").help("Overrides start/end straight path when non-empty"),
            ],
        },
    ]
}

// ------------------------------------------------------------------------------------ validation

pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    for c in &project.components {
        if !is_am(&c.kind) {
            continue;
        }
        let p = P { comp: c, project, case: 0 };
        let err = |out: &mut Vec<Issue>, msg: String| {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        };
        let check_pos = |out: &mut Vec<Issue>, keys: &[&str]| {
            for &k in keys {
                match p.num(k) {
                    Ok(v) if v > 0.0 && v.is_finite() => {}
                    Ok(v) => err(out, format!("'{k}' must be positive (is {v})")),
                    Err(e) => err(out, e),
                }
            }
        };
        match c.kind.as_str() {
            WELD_PROCESS => {
                check_pos(out, &["length", "width", "thickness", "power", "speed", "a", "b", "dt"]);
                if let Ok(eta) = p.num("eta")
                    && (eta <= 0.0 || eta > 1.0)
                {
                    err(out, format!("'eta' must lie in (0, 1] (is {eta})"));
                }
                let wp = p.text("waypoints");
                if !wp.trim().is_empty()
                    && let Err(e) = parse_waypoints(&wp)
                {
                    err(out, e);
                }
            }
            AM_LPBF => {
                check_pos(out, &["length", "height", "layer_thickness"]);
                if let Ok(n) = p.int("n_layers")
                    && n < 1
                {
                    err(out, format!("'n_layers' must be >= 1 (is {n})"));
                }
            }
            AM_QUENCH => {
                check_pos(out, &["radius", "length", "freq_hz", "h_surface", "coil_width", "t_heat", "t_quench", "dt"]);
            }
            HEAT_SOURCE_MOVING => {
                check_pos(out, &["speed", "a", "b"]);
                if let Ok(eta) = p.num("eta")
                    && (eta <= 0.0 || eta > 1.0)
                {
                    err(out, format!("'eta' must lie in (0, 1] (is {eta})"));
                }
                let wp = p.text("waypoints");
                if !wp.trim().is_empty()
                    && let Err(e) = parse_waypoints(&wp)
                {
                    err(out, e);
                }
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------ execution

/// Parses `t,x,y,z,nx,ny,nz,P;...` into [`WeldWaypoint`] items.
pub fn parse_waypoints(spec: &str) -> Result<Vec<WeldWaypoint>, String> {
    let mut out = Vec::new();
    for raw in spec.split(';') {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        let cols: Vec<f64> = s
            .split(',')
            .map(|f| f.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| format!("invalid numeric value in waypoint '{s}': expected 8 comma-separated numbers 't,x,y,z,nx,ny,nz,P' separated by ';'"))?;
        if cols.len() != 8 {
            return Err(format!(
                "waypoint '{s}' must have 8 comma-separated numbers: t,x,y,z,nx,ny,nz,P (entries separated by ';')"
            ));
        }
        out.push(WeldWaypoint::new(
            cols[0],
            [cols[1], cols[2], cols[3]],
            [cols[4], cols[5], cols[6]],
            cols[7],
        ));
    }
    if out.len() < 2 {
        return Err("waypoints must contain at least 2 entries formatted as 't,x,y,z,nx,ny,nz,P; ...'".into());
    }
    for w in out.windows(2) {
        if w[1].t_s < w[0].t_s {
            return Err("waypoint timestamps must be non-decreasing (first column 't' in 't,x,y,z,nx,ny,nz,P; ...')".into());
        }
    }
    Ok(out)
}

/// Evaluates an attached `heat_source_moving` component into a [`WeldHeatSource`] (helper shared with `assemble.rs`).
pub fn heat_source_from_component(p: &P<'_>, t_end_hint_s: f64) -> Result<WeldHeatSource, String> {
    let model = p.choice("heat_model");
    let eta = p.num("eta")?.clamp(1e-3, 1.0);
    let speed = p.num("speed")?.max(1e-6);
    let a = p.num("a")?.max(1e-5);
    let b = p.num("b")?.max(1e-5);
    let kind = if model == HEAT_MODELS[1] {
        WeldHeatSourceKind::GaussianSurface { radius_m: a }
    } else {
        WeldHeatSourceKind::GoldakDoubleEllipsoid {
            a_front_m: p.num("c_f")?.max(1e-5),
            a_rear_m: p.num("c_r")?.max(1e-5),
            b_half_m: a,
            c_depth_m: b,
            f_front: Some(p.num("f_f")?.clamp(0.05, 1.95)),
        }
    };
    let wp_str = p.text("waypoints");
    let waypoints = if !wp_str.trim().is_empty() {
        parse_waypoints(&wp_str)?
    } else {
        let p0 = p.vec3("start_pos")?;
        let p1 = p.vec3("end_pos")?;
        let up = p.vec3("up")?;
        let dist = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2))
            .sqrt()
            .max(1e-9);
        let t_travel = (dist / speed).max(1e-4);
        let t_span = t_travel.max(t_end_hint_s.min(t_travel));
        let p_fn = p.func("power");
        let n_seg = match p_fn {
            FnSpec::Const { .. } => 2,
            _ => 24,
        };
        let mut pts = Vec::with_capacity(n_seg + 1);
        for k in 0..=n_seg {
            let s = k as f64 / n_seg as f64;
            let t = s * t_span;
            let pos = [
                p0[0] + s * (p1[0] - p0[0]),
                p0[1] + s * (p1[1] - p0[1]),
                p0[2] + s * (p1[2] - p0[2]),
            ];
            pts.push(WeldWaypoint::new(t, pos, up, p_fn.eval(t).max(0.0)));
        }
        pts
    };
    Ok(WeldHeatSource {
        kind,
        efficiency: eta,
        waypoints,
        max_zeta_above_m: None,
        normalize_volumetric: false,
    })
}

/// Runs all self-contained AM & welding process components (`weld_process`, `am_lpbf`, `am_quench`)
/// alongside an already-populated Chrono [`CaseResult`], skipping `heat_source_moving` (which
/// Chrono couples directly to FE thermal parts).
pub fn run_standalone_am_components(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project
        .components
        .iter()
        .filter(|c| matches!(c.kind.as_str(), WELD_PROCESS | AM_LPBF | AM_QUENCH))
        .collect();
    if comps.is_empty() {
        return Ok(());
    }
    for (idx, c) in comps.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        let p = P { comp: c, project, case };
        match c.kind.as_str() {
            WELD_PROCESS => run_weld_process(&p, res, cancel, log)?,
            AM_LPBF => run_lpbf(&p, res, log)?,
            AM_QUENCH => run_quench(&p, res, log)?,
            _ => {}
        }
        progress((idx + 1) as f32 / comps.len() as f32);
    }
    Ok(())
}

/// Runs all AM & welding components in `project` and populates `res`.
pub fn run_am_components(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_am(&c.kind)).collect();
    if comps.is_empty() {
        return Ok(());
    }
    for (idx, c) in comps.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        let p = P { comp: c, project, case };
        match c.kind.as_str() {
            WELD_PROCESS => run_weld_process(&p, res, cancel, log)?,
            AM_LPBF => run_lpbf(&p, res, log)?,
            AM_QUENCH => run_quench(&p, res, log)?,
            HEAT_SOURCE_MOVING if !analysis_map::is_wired_to_am_analysis(project, c.id) => {
                run_moving_source_standalone(&p, project.study.t_end, res, log)?;
            }
            _ => {}
        }
        progress((idx + 1) as f32 / comps.len() as f32);
    }
    Ok(())
}

fn push_series(res: &mut CaseResult, comp: &str, name: &str, unit: &str, t: &[f64], y: &[f64]) {
    if res.time.is_empty() {
        res.time = t.to_vec();
    }
    let data: Vec<f64> = res.time.iter().map(|&tt| interp_series(t, y, tt)).collect();
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(data);
}

fn push_scalar(res: &mut CaseResult, comp: &str, name: &str, unit: &str, val: f64) {
    res.metrics.push((comp.into(), name.into(), val, unit.into()));
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    let n = res.time.len();
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(vec![val; n]);
}

fn interp_series(t: &[f64], y: &[f64], x: f64) -> f64 {
    if t.is_empty() || y.is_empty() {
        return f64::NAN;
    }
    if x <= t[0] {
        return y[0];
    }
    for i in 1..t.len().min(y.len()) {
        if x <= t[i] {
            let dt = t[i] - t[i - 1];
            let w = if dt > 0.0 { (x - t[i - 1]) / dt } else { 1.0 };
            return y[i - 1] + w * (y[i] - y[i - 1]);
        }
    }
    y[y.len() - 1]
}

fn elem_scalar_to_nodes(mesh: &WeldMesh3d, elem_vals: &[f64]) -> Vec<f64> {
    let nn = mesh.nodes.len();
    let mut sum = vec![0.0; nn];
    let mut cnt = vec![0usize; nn];
    match &mesh.elems {
        WeldElems::Tet4(tets) => {
            for (e, tet) in tets.iter().enumerate() {
                let v = elem_vals.get(e).copied().unwrap_or(0.0);
                for &n in tet {
                    sum[n] += v;
                    cnt[n] += 1;
                }
            }
        }
        WeldElems::Hex8(hexs) => {
            for (e, hex) in hexs.iter().enumerate() {
                let v = elem_vals.get(e).copied().unwrap_or(0.0);
                for &n in hex {
                    sum[n] += v;
                    cnt[n] += 1;
                }
            }
        }
    }
    (0..nn)
        .map(|i| if cnt[i] > 0 { sum[i] / cnt[i] as f64 } else { 0.0 })
        .collect()
}

fn run_weld_process(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err(STOPPED.into());
    }
    let comp = p.comp.name.clone();
    let mut mat = match p.choice("material").as_str() {
        "316L stainless steel" => WeldMaterial::stainless_316l(),
        "Ti-6Al-4V" => WeldMaterial::ti6al4v(),
        "Inconel 718" => WeldMaterial::inconel_718(),
        "Al 6061" => WeldMaterial::aluminum_6061(),
        _ => WeldMaterial::structural_steel_s355(),
    };
    let mut lx = p.num("length")?.max(1e-3);
    let mut ly = p.num("width")?.max(1e-3);
    let mut lz = p.num("thickness")?.max(5e-4);

    // Extract plate dimensions and explicit material overrides from connected fe_solid on 'part'
    let parts = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part"],
        &["fe_solid", "fe_shell"],
    );
    if let Some(part) = parts.first() {
        if let Some([bx, by, bz]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "length") && bx > 1e-3 {
                lx = bx;
            }
            if !analysis_map::is_param_driven(p.comp, "width") && by > 1e-3 {
                ly = by;
            }
            if !analysis_map::is_param_driven(p.comp, "thickness") && bz > 5e-4 {
                lz = bz;
            }
        }
        let scale_table = |tbl: &mut [(f64, f64)], target0: f64| {
            if let Some(&(_, base)) = tbl.first()
                && base > 1e-12
                && target0 > 0.0
            {
                let ratio = target0 / base;
                for pair in tbl.iter_mut() {
                    pair.1 *= ratio;
                }
            }
        };
        if let Some(rho) = analysis_map::eval_part_material(p.project, p.case, part, "rho")
            && rho > 0.0
        {
            mat.rho = rho;
        }
        if let Some(nu) = analysis_map::eval_part_material(p.project, p.case, part, "nu")
            && (0.0..0.5).contains(&nu)
        {
            mat.poisson = nu;
        }
        if let Some(e_mod) = analysis_map::eval_part_material(p.project, p.case, part, "E")
            && e_mod > 0.0
        {
            scale_table(&mut mat.young_table, e_mod);
        }
        if let Some(k_th) = analysis_map::eval_part_material(p.project, p.case, part, "k")
            && k_th > 0.0
        {
            scale_table(&mut mat.k_table, k_th);
        }
        if let Some(cp) = analysis_map::eval_part_material(p.project, p.case, part, "cp")
            && cp > 0.0
        {
            scale_table(&mut mat.cp_table, cp);
        }
        if let Some(alpha) = analysis_map::eval_part_material(p.project, p.case, part, "alpha")
            && alpha > 0.0
        {
            scale_table(&mut mat.alpha_table, alpha);
        }
    }

    let nx = (p.int("nx")? as usize).clamp(2, 64);
    let ny = (p.int("ny")? as usize).clamp(2, 32);
    let nz = (p.int("nz")? as usize).clamp(1, 16);
    let bead_birth = p.boolean("bead_birth");
    let use_tet = p.choice("elem_kind") == WELD_ELEMS[1];

    let mut mesh = if bead_birth && !use_tet {
        let bw = p.num("bead_width")?.clamp(1e-4, 0.8 * ly);
        let bh = p.num("bead_height")?.clamp(1e-4, lz);
        let ny_half = (ny / 2).max(1);
        WeldMesh3d::structured_hex8_plate_with_bead(lx, ly, lz, nx, ny_half, nz, bw, bh)
    } else if use_tet {
        WeldMesh3d::structured_tet4_plate(lx, ly, lz, nx, ny, nz)
    } else {
        WeldMesh3d::structured_hex8_plate(lx, ly, lz, nx, ny, nz)
    };

    let mut power = p.num("power")?.max(0.0);
    let mut eta = p.num("eta")?.clamp(1e-3, 1.0);
    let mut speed = p.num("speed")?.max(1e-5);
    let mut a = p.num("a")?.max(1e-5);
    let mut b = p.num("b")?.max(1e-5);
    let mut c_f = p.num("c_f").unwrap_or(a).max(1e-5);
    let mut c_r = p.num("c_r").unwrap_or(2.0 * a).max(1e-5);
    let mut f_f = p.num("f_f").unwrap_or(0.6).clamp(0.05, 1.95);
    let mut heat_model_str = p.choice("heat_model");
    let mut wp_str = p.text("waypoints");

    // Extract arc/laser parameters from connected heat_source_moving (respecting Value::Param)
    let moving_srcs = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part"],
        &[HEAT_SOURCE_MOVING],
    );
    if let Some(src_c) = moving_srcs.first() {
        let ps = P { comp: src_c, project: p.project, case: p.case };
        if !analysis_map::is_param_driven(p.comp, "power")
            && analysis_map::has_non_default_param(src_c, "power")
        {
            let pv = ps.func("power").eval(0.0);
            if pv.is_finite() && pv >= 0.0 {
                power = pv;
            }
        }
        if !analysis_map::is_param_driven(p.comp, "eta")
            && let Some(v) = analysis_map::eval_explicit_num(p.project, p.case, src_c, "eta")
            && v > 0.0
        {
            eta = v.clamp(1e-3, 1.0);
        }
        if !analysis_map::is_param_driven(p.comp, "speed")
            && let Some(v) = analysis_map::eval_explicit_num(p.project, p.case, src_c, "speed")
            && v > 0.0
        {
            speed = v.max(1e-5);
        }
        if !analysis_map::is_param_driven(p.comp, "a")
            && let Some(v) = analysis_map::eval_explicit_num(p.project, p.case, src_c, "a")
            && v > 0.0
        {
            a = v.max(1e-5);
        }
        if !analysis_map::is_param_driven(p.comp, "b")
            && let Some(v) = analysis_map::eval_explicit_num(p.project, p.case, src_c, "b")
            && v > 0.0
        {
            b = v.max(1e-5);
        }
        if !analysis_map::is_param_driven(p.comp, "c_f")
            && let Some(v) = analysis_map::eval_explicit_num(p.project, p.case, src_c, "c_f")
            && v > 0.0
        {
            c_f = v.max(1e-5);
        }
        if !analysis_map::is_param_driven(p.comp, "c_r")
            && let Some(v) = analysis_map::eval_explicit_num(p.project, p.case, src_c, "c_r")
            && v > 0.0
        {
            c_r = v.max(1e-5);
        }
        if !analysis_map::is_param_driven(p.comp, "f_f")
            && let Some(v) = analysis_map::eval_explicit_num(p.project, p.case, src_c, "f_f")
            && v > 0.0
        {
            f_f = v.clamp(0.05, 1.95);
        }
        if !analysis_map::is_param_driven(p.comp, "heat_model")
            && analysis_map::has_non_default_param(src_c, "heat_model")
        {
            heat_model_str = ps.choice("heat_model");
        }
        if !analysis_map::is_param_driven(p.comp, "waypoints")
            && analysis_map::has_non_default_param(src_c, "waypoints")
        {
            let sw = ps.text("waypoints");
            if !sw.trim().is_empty() {
                wp_str = sw;
            }
        }
    }

    let heat_kind = if heat_model_str == HEAT_MODELS[1] {
        WeldHeatSourceKind::GaussianSurface { radius_m: a }
    } else {
        WeldHeatSourceKind::GoldakDoubleEllipsoid {
            a_front_m: c_f,
            a_rear_m: c_r,
            b_half_m: a,
            c_depth_m: b,
            f_front: Some(f_f),
        }
    };

    let bead_h = if bead_birth && !use_tet { p.num("bead_height")?.max(1e-4) } else { 0.0 };
    let z_torch = bead_h;
    let mut source = if !wp_str.trim().is_empty() {
        WeldHeatSource {
            kind: heat_kind,
            efficiency: eta,
            waypoints: parse_waypoints(&wp_str)?,
            max_zeta_above_m: None,
            normalize_volumetric: false,
        }
    } else if p.boolean("arc_dropout") {
        let x0 = 0.08 * lx;
        let x3 = 0.92 * lx;
        let f_s = p.num("dropout_frac_start")?.clamp(0.05, 0.9);
        let f_e = p.num("dropout_frac_end")?.clamp(f_s + 0.02, 0.98);
        let x1 = x0 + f_s * (x3 - x0);
        let x2 = x0 + f_e * (x3 - x0);
        let y_mid = 0.0;
        let t1 = (x1 - x0) / speed;
        let t2 = (x2 - x0) / speed;
        let t3 = (x3 - x0) / speed;
        let eps_t = 1e-4_f64.min(0.1 * t1).min(0.1 * (t3 - t2)).max(1e-8);
        WeldHeatSource {
            kind: heat_kind,
            efficiency: eta,
            waypoints: vec![
                WeldWaypoint::new(0.0, [x0, y_mid, z_torch], [0.0, 0.0, 1.0], power),
                WeldWaypoint::new((t1 - eps_t).max(0.0), [x1, y_mid, z_torch], [0.0, 0.0, 1.0], power),
                WeldWaypoint::new(t1, [x1, y_mid, z_torch], [0.0, 0.0, 1.0], 0.0),
                WeldWaypoint::new(t2, [x2, y_mid, z_torch], [0.0, 0.0, 1.0], 0.0),
                WeldWaypoint::new((t2 + eps_t).min(t3), [x2, y_mid, z_torch], [0.0, 0.0, 1.0], power),
                WeldWaypoint::new(t3, [x3, y_mid, z_torch], [0.0, 0.0, 1.0], power),
            ],
            max_zeta_above_m: None,
            normalize_volumetric: false,
        }
    } else {
        WeldHeatSource::straight_goldak(
            [0.08 * lx, 0.0, z_torch],
            [0.92 * lx, 0.0, z_torch],
            [0.0, 0.0, 1.0],
            speed,
            power,
            eta,
            c_f,
            c_r,
            a,
            b,
        )
    };
    source.kind = heat_kind;

    let t_travel = source.waypoints.last().map(|w| w.t_s).unwrap_or(0.0);
    if bead_birth {
        let r_act = a.max(b).max(c_f).max(0.5 * lx / nx as f64);
        let reg = mesh.elem_region.clone();
        mesh.assign_birth_times_from_path(&source, r_act, |e, _| reg[e] == 1);
    }

    // Boundary clamps (plate z in [-lz, 0], y in [-ly/2, ly/2])
    let mut fixed_dofs = Vec::new();
    let clamp = p.choice("clamp_mode");
    for (nid, pt) in mesh.nodes.iter().enumerate() {
        let fix = if clamp == WELD_CLAMPS[1] {
            pt[0] <= 1e-7 || pt[0] >= lx - 1e-7
        } else if clamp == WELD_CLAMPS[2] {
            (pt[0] <= 1e-7 || pt[0] >= lx - 1e-7)
                && (pt[1] <= -0.5 * ly + 1e-7 || pt[1] >= 0.5 * ly - 1e-7)
                && pt[2] <= -lz + 1e-7
        } else {
            pt[0] <= 1e-7
        };
        if fix {
            fixed_dofs.push((3 * nid, 0.0));
            fixed_dofs.push((3 * nid + 1, 0.0));
            fixed_dofs.push((3 * nid + 2, 0.0));
        }
    }

    let mut t_init = p.num("t_init")?;
    let mut t_amb = t_init;
    let mut h_conv = p.num("h_conv")?.max(0.0);
    let mut h_fix = p.num("h_fixture")?.max(0.0);

    // Extract convection h / ambient T and initial/preheat T from connected thermal BCs
    let conv_bcs = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part", "thermal"],
        &["convection_bc", "th_convection"],
    );
    let mut h_vals: Vec<(f64, Option<f64>)> = Vec::new();
    for cc in &conv_bcs {
        if let Some(hv) = analysis_map::eval_explicit_num(p.project, p.case, cc, "h")
            && hv >= 0.0
        {
            h_vals.push((hv, analysis_map::eval_comp_temp(p.project, p.case, cc)));
        }
    }
    h_vals.sort_by(|x, y| x.0.total_cmp(&y.0));
    if let Some(&(h_lo, t_lo)) = h_vals.first() {
        if !analysis_map::is_param_driven(p.comp, "h_conv") {
            h_conv = h_lo;
        }
        if let Some(tv) = t_lo
            && !analysis_map::is_param_driven(p.comp, "t_init")
        {
            t_amb = tv;
        }
    }
    if h_vals.len() >= 2 && !analysis_map::is_param_driven(p.comp, "h_fixture") {
        h_fix = h_vals.last().unwrap().0;
    }
    let temp_bcs = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part", "thermal"],
        &["temperature_bc", "th_temperature"],
    );
    if !analysis_map::is_param_driven(p.comp, "t_init")
        && let Some(tv) = temp_bcs
            .iter()
            .find_map(|tc| analysis_map::eval_comp_temp(p.project, p.case, tc))
    {
        t_init = tv;
        if h_vals.is_empty() {
            t_amb = tv;
        }
    }

    let cfg = WeldProcessConfig {
        t_init_k: t_init,
        t_ambient_k: t_amb,
        h_conv_w_m2k: h_conv,
        bottom_fixture_conv: if h_fix > 0.0 { Some((h_fix, t_amb)) } else { None },
        t_end_s: t_travel + p.num("t_cool")?.max(0.1),
        dt_s: p.num("dt")?.clamp(1e-3, 10.0),
        fixed_dofs,
        fixed_temps: Vec::new(),
        max_newton_iters: 20,
        mech_rel_tol: 1e-6,
        store_snapshots: p.boolean("record_frames"),
    };

    let solver = WeldBirthSolver::new(mesh.clone(), mat.clone(), source.clone(), cfg);
    let wr = solver.solve()?;

    let times: Vec<f64> = wr.history.iter().map(|h| h.t_s).collect();
    let t_max_hist: Vec<f64> = wr.history.iter().map(|h| h.t_max_k).collect();
    let t_weld_hist: Vec<f64> = wr.history.iter().map(|h| h.t_weld_zone_k).collect();
    let dist_hist: Vec<f64> = wr.history.iter().map(|h| h.max_distortion_m).collect();
    let vm_hist: Vec<f64> = wr.history.iter().map(|h| h.max_vm_stress_pa).collect();
    let pwr_hist: Vec<f64> = wr.history.iter().map(|h| h.active_power_w).collect();

    push_series(res, &comp, "T_max", "K", &times, &t_max_hist);
    push_series(res, &comp, "T_weld", "K", &times, &t_weld_hist);
    push_series(res, &comp, "max_distortion", "m", &times, &dist_hist);
    push_series(res, &comp, "max_vm_stress", "Pa", &times, &vm_hist);
    push_series(res, &comp, "active_power", "W", &times, &pwr_hist);

    let peak_t_all = wr.temp_peak_k.iter().copied().fold(0.0_f64, f64::max);
    let final_t_weld = t_weld_hist.last().copied().unwrap_or(t_init);
    push_scalar(res, &comp, "T_max_peak", "K", peak_t_all);
    res.metrics.push((comp.clone(), "T_max".into(), peak_t_all, "K".into()));
    res.metrics.push((comp.clone(), "T_weld".into(), final_t_weld, "K".into()));
    push_scalar(res, &comp, "melt_length", "m", wr.melted_length_m);
    push_scalar(res, &comp, "path_length", "m", wr.path_length_m);
    push_scalar(res, &comp, "unmelted_gap", "m", wr.unmelted_gap_m);
    push_scalar(res, &comp, "t_85", "s", wr.t_85_mean_s);
    push_scalar(res, &comp, "fusion_depth", "m", wr.fusion_depth_m);
    push_scalar(res, &comp, "fusion_width", "m", wr.fusion_width_m);
    res.metrics.push((comp.clone(), "max_distortion".into(), wr.max_distortion_m, "m".into()));
    res.metrics.push((comp.clone(), "max_vm_stress".into(), wr.max_vm_stress_pa, "Pa".into()));
    push_scalar(res, &comp, "max_plastic_strain", "-", wr.max_pbar);
    push_scalar(res, &comp, "energy_balance_rel_err", "-", wr.energy_balance_rel_err);

    // 3D FE fields for visualizer
    let (verts, tris, lines) = weld_mesh_surface(&mesh);
    let n_tris = tris.len();
    let last_t = *times.last().unwrap_or(&0.0);
    if !wr.snapshots.is_empty() {
        let snap_t: Vec<f64> = wr.snapshots.iter().map(|s| s.t_s).collect();
        let temp_frames: Vec<Vec<[f32; 2]>> = wr
            .snapshots
            .iter()
            .map(|s| s.temp_k.iter().map(|&v| [v as f32, 0.0]).collect())
            .collect();
        let disp_frames: Vec<Vec<[f32; 2]>> = wr
            .snapshots
            .iter()
            .map(|s| {
                s.u_m
                    .chunks_exact(3)
                    .map(|u| [(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() as f32, 0.0])
                    .collect()
            })
            .collect();
        let vm_frames: Vec<Vec<[f32; 2]>> = wr
            .snapshots
            .iter()
            .map(|s| s.vm_stress_node_pa.iter().map(|&v| [v as f32, 0.0]).collect())
            .collect();
        for (fname, unit, values) in [
            ("Temperature", "K", temp_frames),
            ("Displacement |u|", "m", disp_frames),
            ("Von Mises Stress", "Pa", vm_frames),
        ] {
            res.fields.push(FieldResult {
                comp: comp.clone(),
                name: fname.into(),
                unit: unit.into(),
                freqs: snap_t.clone(),
                verts: verts.clone(),
                tris: tris.clone(),
                kinds: vec![1; n_tris],
                lines: lines.clone(),
                points: vec![],
                values,
                ..Default::default()
            });
        }
    } else {
        let u_mag: Vec<[f32; 2]> = wr
            .u_final_m
            .chunks_exact(3)
            .map(|u| [(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() as f32, 0.0])
            .collect();
        res.fields.push(FieldResult {
            comp: comp.clone(),
            name: "Temperature".into(),
            unit: "K".into(),
            freqs: vec![last_t],
            verts: verts.clone(),
            tris: tris.clone(),
            kinds: vec![1; n_tris],
            lines: lines.clone(),
            values: vec![wr.temp_final_k.iter().map(|&v| [v as f32, 0.0]).collect()],
            ..Default::default()
        });
        res.fields.push(FieldResult {
            comp: comp.clone(),
            name: "Displacement |u|".into(),
            unit: "m".into(),
            freqs: vec![last_t],
            verts: verts.clone(),
            tris: tris.clone(),
            kinds: vec![1; n_tris],
            lines: lines.clone(),
            values: vec![u_mag],
            ..Default::default()
        });
        res.fields.push(FieldResult {
            comp: comp.clone(),
            name: "Von Mises Stress".into(),
            unit: "Pa".into(),
            freqs: vec![last_t],
            verts: verts.clone(),
            tris: tris.clone(),
            kinds: vec![1; n_tris],
            lines: lines.clone(),
            values: vec![wr.vm_stress_node_pa.iter().map(|&v| [v as f32, 0.0]).collect()],
            ..Default::default()
        });
    }

    let pbar_node = elem_scalar_to_nodes(&mesh, &wr.pbar_elem);
    for (fname, unit, vals) in [
        ("Peak Temperature", "K", &wr.temp_peak_k),
        ("Equivalent Plastic Strain", "-", &pbar_node),
    ] {
        res.fields.push(FieldResult {
            comp: comp.clone(),
            name: fname.into(),
            unit: unit.into(),
            freqs: vec![last_t],
            verts: verts.clone(),
            tris: tris.clone(),
            kinds: vec![1; n_tris],
            lines: lines.clone(),
            values: vec![vals.iter().map(|&v| [v as f32, 0.0]).collect()],
            ..Default::default()
        });
    }

    let ros_t85 = rosenthal_3d_t85(eta * power, speed, mat.k(973.15), t_init);
    log(format!(
        "{comp}: T_max={peak_t_all:.1} K, melt_length={:.2}/{:.2} mm (gap={:.2} mm), t_85={:.2} s (Rosenthal ref {:.2} s), max |u|={:.3e} m, max σ_vM={:.1} MPa, bal={:.2e}",
        wr.melted_length_m * 1e3,
        wr.path_length_m * 1e3,
        wr.unmelted_gap_m * 1e3,
        wr.t_85_mean_s,
        ros_t85,
        wr.max_distortion_m,
        wr.max_vm_stress_pa * 1e-6,
        wr.energy_balance_rel_err,
    ));
    Ok(())
}

fn run_lpbf(p: &P<'_>, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comp = p.comp.name.clone();
    let mut mat = match p.choice("material").as_str() {
        "Inconel 718" => LpbfMaterial::inconel_718(),
        "316L Stainless Steel" => LpbfMaterial::stainless_316l(),
        "AlSi10Mg" => LpbfMaterial::alsi10mg(),
        _ => LpbfMaterial::ti6al4v(),
    };
    let mut lx = p.num("length")?.max(1e-3);
    let mut ly = p.num("width").unwrap_or(0.008).max(1e-3);
    let mut lz = p.num("height")?.max(1e-3);

    // Extract build-part dimensions and explicit alloy overrides from connected fe_solid on 'part'
    let parts = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part"],
        &["fe_solid", "fe_shell"],
    );
    if let Some(part) = parts.first() {
        if let Some([bx, by, bz]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "length") && bx > 1e-3 {
                lx = bx;
            }
            if !analysis_map::is_param_driven(p.comp, "width") && by > 1e-3 {
                ly = by;
            }
            if !analysis_map::is_param_driven(p.comp, "height") && bz > 1e-3 {
                lz = bz;
            }
        }
        if let Some(e_mod) = analysis_map::eval_part_material(p.project, p.case, part, "E")
            && e_mod > 0.0
        {
            mat.young_pa = e_mod;
        }
        if let Some(nu) = analysis_map::eval_part_material(p.project, p.case, part, "nu")
            && (0.0..0.5).contains(&nu)
        {
            mat.poisson = nu;
        }
        if let Some(alpha) = analysis_map::eval_part_material(p.project, p.case, part, "alpha")
            && alpha > 0.0
        {
            mat.alpha_cte = alpha;
        }
    }
    let bed_temp_k = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part", "thermal"],
        &["temperature_bc", "th_temperature"],
    )
    .iter()
    .find_map(|tc| analysis_map::eval_comp_temp(p.project, p.case, tc));
    if let Some(tb) = bed_temp_k {
        res.metrics.push((comp.clone(), "bed_temperature".into(), tb, "K".into()));
    }
    let nx = (p.int("nx")? as usize).clamp(4, 64);
    let ny = (p.int("ny").unwrap_or(2) as usize).clamp(1, 16);
    let n_layers = (p.int("n_layers")? as usize).clamp(1, 32);
    let t_layer = p.num("layer_thickness")?.max(1e-7);
    let eps = InherentStrain::new(p.num("eps_xx")?, p.num("eps_yy")?, p.num("eps_zz")?);
    let is_cantilever = p.choice("specimen") == LPBF_SPECIMENS[0];
    let release_supp = is_cantilever && p.boolean("release_supports");
    let do_comp = p.boolean("compensate");
    let comp_iters = (p.int("comp_iters").unwrap_or(4) as usize).clamp(1, 12);
    let comp_alpha = p.num("comp_alpha").unwrap_or(1.0).clamp(0.1, 1.5);
    let dim = p.choice("dim");

    if dim == LPBF_DIMS[0] {
        let mesh = WeldMesh3d::structured_hex8_plate(lx, ly, lz, nx, ny, n_layers);
        let WeldElems::Hex8(elems) = mesh.elems.clone() else {
            return Err("internal LPBF Hex8 mesh error".into());
        };
        let lpbf_mesh = Lpbf3dMesh { nodes: mesh.nodes.clone(), elems };
        let ne = lpbf_mesh.elems.len();
        let mut elem_layer = vec![0usize; ne];
        let mut elem_strain = vec![eps; ne];
        let mut is_support = vec![false; ne];
        for e in 0..ne {
            let c = mesh.elem_centroid(e);
            let l = (((c[2] + lz) / lz) * n_layers as f64).floor() as usize;
            elem_layer[e] = l.min(n_layers - 1);
            if release_supp && c[0] > 0.35 * lx && c[2] < -lz + 0.35 * lz {
                is_support[e] = true;
                elem_strain[e] = InherentStrain::default();
            }
        }
        let ndof = 3 * lpbf_mesh.nodes.len();
        let mut base_fixed = vec![false; ndof];
        let mut support_fixed = vec![false; ndof];
        for (i, pt) in lpbf_mesh.nodes.iter().enumerate() {
            if pt[2] <= -lz + 1e-7 && (!is_cantilever || pt[0] <= 0.25 * lx + 1e-7) {
                base_fixed[3 * i] = true;
                base_fixed[3 * i + 1] = true;
                base_fixed[3 * i + 2] = true;
            } else if release_supp && pt[2] <= -lz + 1e-7 && pt[0] > 0.25 * lx {
                support_fixed[3 * i + 2] = true;
            }
        }
        let mut solver = Lpbf3dSolver::new(lpbf_mesh, mat, elem_layer, elem_strain);
        solver.is_support = is_support;
        solver.base_fixed = base_fixed;
        solver.support_fixed = support_fixed;

        let (r, recoater) = solver.solve_with_recoater_check(t_layer)?;
        let max_vm = r.von_mises_elem.iter().copied().fold(0.0_f64, f64::max);
        push_scalar(res, &comp, "max_displacement", "m", r.max_displacement_m);
        push_scalar(res, &comp, "max_vm_stress", "Pa", max_vm);
        push_scalar(res, &comp, "recoater_max_upward", "m", recoater.max_upward_protrusion_m);
        push_scalar(res, &comp, "recoater_min_clearance", "m", recoater.min_clearance_m);
        push_scalar(
            res,
            &comp,
            "recoater_collision_risk",
            "-",
            if recoater.collision_risk { 1.0 } else { 0.0 },
        );

        let lx_axis: Vec<f64> = (1..=recoater.layer_max_upward_m.len()).map(|k| k as f64).collect();
        if lx_axis.len() >= 2 {
            res.curves.push(Curve {
                comp: comp.clone(),
                name: "Layer upward curl vs layer".into(),
                x_name: "Layer".into(),
                x_unit: "-".into(),
                unit: "m".into(),
                x: lx_axis,
                y: recoater.layer_max_upward_m.clone(),
                log_x: false,
                log_y: false,
                domain: CurveDomain::Other,
            });
        }

        if do_comp {
            let (_, hist) = solver.compensate_geometry(comp_iters, comp_alpha, 1e-8)?;
            if let Some(last) = hist.last() {
                push_scalar(res, &comp, "compensated_max_error", "m", last.max_error_m);
                push_scalar(res, &comp, "compensated_rms_error", "m", last.rms_error_m);
            }
            if hist.len() >= 2 {
                res.curves.push(Curve {
                    comp: comp.clone(),
                    name: "Pre-distortion compensation error".into(),
                    x_name: "Iteration".into(),
                    x_unit: "-".into(),
                    unit: "m".into(),
                    x: hist.iter().map(|s| (s.iter + 1) as f64).collect(),
                    y: hist.iter().map(|s| s.max_error_m).collect(),
                    log_x: false,
                    log_y: false,
                    domain: CurveDomain::Other,
                });
            }
        }

        let (verts, tris, lines) = weld_mesh_surface(&mesh);
        let n_tris = tris.len();
        let u_mag: Vec<[f32; 2]> = r
            .u_released
            .chunks_exact(3)
            .map(|u| [(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() as f32, 0.0])
            .collect();
        let vm_node = elem_scalar_to_nodes(&mesh, &r.von_mises_elem);
        res.fields.push(FieldResult {
            comp: comp.clone(),
            name: "Displacement |u|".into(),
            unit: "m".into(),
            freqs: vec![0.0],
            verts: verts.clone(),
            tris: tris.clone(),
            kinds: vec![1; n_tris],
            lines: lines.clone(),
            values: vec![u_mag],
            ..Default::default()
        });
        res.fields.push(FieldResult {
            comp: comp.clone(),
            name: "Von Mises Stress".into(),
            unit: "Pa".into(),
            freqs: vec![0.0],
            verts,
            tris,
            kinds: vec![1; n_tris],
            lines,
            values: vec![vm_node.iter().map(|&v| [v as f32, 0.0]).collect()],
            ..Default::default()
        });
        log(format!(
            "{comp}: 3D LPBF max |u|={:.3e} m, max σ_vM={:.1} MPa, recoater min clearance={:.3e} m (risk={})",
            r.max_displacement_m,
            max_vm * 1e-6,
            recoater.min_clearance_m,
            recoater.collision_risk
        ));
    } else {
        let plane = if dim == LPBF_DIMS[2] { PlaneKind::Stress } else { PlaneKind::Strain };
        let xs: Vec<f64> = (0..=nx).map(|i| lx * i as f64 / nx as f64).collect();
        let ys: Vec<f64> = (0..=n_layers).map(|j| lz * j as f64 / n_layers as f64).collect();
        let mesh = Mesh2d::tensor(&xs, &ys, ElemKind::Q4);
        let ne = mesh.elems.len();
        let mut elem_layer = vec![0usize; ne];
        let mut elem_strain = vec![eps; ne];
        let mut is_support = vec![false; ne];
        for e in 0..ne {
            let cs = mesh.elem_coords(e);
            let cx = cs.iter().map(|q| q[0]).sum::<f64>() / cs.len() as f64;
            let cy = cs.iter().map(|q| q[1]).sum::<f64>() / cs.len() as f64;
            let l = ((cy / lz) * n_layers as f64).floor() as usize;
            elem_layer[e] = l.min(n_layers - 1);
            if release_supp && cx > 0.35 * lx && cy < 0.35 * lz {
                is_support[e] = true;
                elem_strain[e] = InherentStrain::default();
            }
        }
        let ndof = 2 * mesh.nodes.len();
        let mut base_fixed = vec![false; ndof];
        let mut support_fixed = vec![false; ndof];
        for (i, pt) in mesh.nodes.iter().enumerate() {
            if pt[1] <= 1e-7 && (!is_cantilever || pt[0] <= 0.25 * lx + 1e-7) {
                base_fixed[2 * i] = true;
                base_fixed[2 * i + 1] = true;
            } else if release_supp && pt[1] <= 1e-7 && pt[0] > 0.25 * lx {
                support_fixed[2 * i + 1] = true;
            }
        }
        let mut solver = Lpbf2dSolver::new(mesh.clone(), mat, plane, 1.0, elem_layer, elem_strain);
        solver.is_support = is_support;
        solver.base_fixed = base_fixed;
        solver.support_fixed = support_fixed;

        let (r, recoater) = solver.solve_with_recoater_check(t_layer)?;
        let max_vm = r.von_mises_elem.iter().copied().fold(0.0_f64, f64::max);
        push_scalar(res, &comp, "max_displacement", "m", r.max_displacement_m);
        push_scalar(res, &comp, "max_vm_stress", "Pa", max_vm);
        push_scalar(res, &comp, "recoater_max_upward", "m", recoater.max_upward_protrusion_m);
        push_scalar(res, &comp, "recoater_min_clearance", "m", recoater.min_clearance_m);
        push_scalar(
            res,
            &comp,
            "recoater_collision_risk",
            "-",
            if recoater.collision_risk { 1.0 } else { 0.0 },
        );

        if do_comp {
            let (_, hist) = solver.compensate_geometry(comp_iters, comp_alpha, 1e-8)?;
            if let Some(last) = hist.last() {
                push_scalar(res, &comp, "compensated_max_error", "m", last.max_error_m);
                push_scalar(res, &comp, "compensated_rms_error", "m", last.rms_error_m);
            }
        }

        let verts: Vec<[f32; 3]> = mesh.nodes.iter().map(|q| [q[0] as f32, q[1] as f32, 0.0]).collect();
        let mut tris = Vec::with_capacity(2 * mesh.elems.len());
        for e in &mesh.elems {
            tris.push([e[0] as u32, e[1] as u32, e[2] as u32]);
            tris.push([e[0] as u32, e[2] as u32, e[3] as u32]);
        }
        let lines: Vec<[[f32; 3]; 2]> = mesh
            .boundary_edges()
            .iter()
            .map(|ed| [verts[ed.nodes[0]], verts[ed.nodes[1]]])
            .collect();
        let u_mag: Vec<[f32; 2]> = r
            .u_released
            .chunks_exact(2)
            .map(|u| [u[0].hypot(u[1]) as f32, 0.0])
            .collect();
        res.fields.push(FieldResult {
            comp: comp.clone(),
            name: "Displacement |u|".into(),
            unit: "m".into(),
            freqs: vec![0.0],
            verts,
            tris: tris.clone(),
            kinds: vec![0; tris.len()],
            lines,
            values: vec![u_mag],
            ..Default::default()
        });
        log(format!(
            "{comp}: 2D LPBF max |u|={:.3e} m, max σ_vM={:.1} MPa, recoater min clearance={:.3e} m",
            r.max_displacement_m,
            max_vm * 1e-6,
            recoater.min_clearance_m,
        ));
    }
    Ok(())
}

fn run_quench(p: &P<'_>, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comp = p.comp.name.clone();
    let mat = match p.choice("steel").as_str() {
        "AISI 4140" => CurieMaterial::steel_4140(),
        "AISI 52100" => CurieMaterial::steel_52100(),
        _ => CurieMaterial::steel_1045(),
    };
    let nr = (p.int("nr")? as usize).clamp(8, 200);
    let nz = (p.int("nz")? as usize).clamp(1, 80);
    let mut radius = p.num("radius")?.max(1e-3);
    let mut len = p.num("length")?.max(1e-3);
    let mut freq_hz = p.num("freq_hz")?.max(50.0);
    let mut h_air = p.num("h_air")?.max(0.0);
    let mut h_quench = p.num("h_quench")?.max(0.0);
    let mut t_init = p.num("t_init")?;
    let mut t_quench_fluid = p.num("t_quench_fluid")?;

    // Extract shaft cylinder radius & length from connected fe_solid / body on 'part'
    let parts = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part"],
        &["fe_solid", "body"],
    );
    if let Some(part) = parts.first()
        && let Some((r_cyl, l_cyl)) = analysis_map::part_cylinder_dims(p.project, p.case, part)
    {
        if !analysis_map::is_param_driven(p.comp, "radius") && r_cyl > 1e-3 {
            radius = r_cyl;
        }
        if !analysis_map::is_param_driven(p.comp, "length") && l_cyl > 1e-3 {
            len = l_cyl;
        }
    }

    // Extract spray quench convection h_quench / t_quench_fluid (and air convection if two BCs wired)
    let conv_bcs = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part", "thermal"],
        &["convection_bc", "th_convection"],
    );
    let mut convs: Vec<(f64, Option<f64>)> = Vec::new();
    for cc in &conv_bcs {
        if let Some(hv) = analysis_map::eval_explicit_num(p.project, p.case, cc, "h")
            && hv >= 0.0
        {
            convs.push((hv, analysis_map::eval_comp_temp(p.project, p.case, cc)));
        }
    }
    convs.sort_by(|a, b| a.0.total_cmp(&b.0));
    if convs.len() >= 2 {
        if !analysis_map::is_param_driven(p.comp, "h_air") {
            h_air = convs[0].0;
        }
        let &(hq, tq) = convs.last().unwrap();
        if !analysis_map::is_param_driven(p.comp, "h_quench") {
            h_quench = hq;
        }
        if let Some(tv) = tq
            && !analysis_map::is_param_driven(p.comp, "t_quench_fluid")
        {
            t_quench_fluid = tv;
        }
    } else if let Some(&(hv, tq)) = convs.first() {
        if hv >= 100.0 {
            if !analysis_map::is_param_driven(p.comp, "h_quench") {
                h_quench = hv;
            }
            if let Some(tv) = tq
                && !analysis_map::is_param_driven(p.comp, "t_quench_fluid")
            {
                t_quench_fluid = tv;
            }
        } else if !analysis_map::is_param_driven(p.comp, "h_air") {
            h_air = hv;
        }
    }

    // Extract initial temperature from wired temperature_bc / th_temperature
    if !analysis_map::is_param_driven(p.comp, "t_init")
        && let Some(ti) = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["part", "thermal"],
            &["temperature_bc", "th_temperature"],
        )
        .iter()
        .find_map(|tc| analysis_map::eval_comp_temp(p.project, p.case, tc))
    {
        t_init = ti;
    }

    // Extract induction frequency from connected magnetic domain/coil when explicitly set
    if !analysis_map::is_param_driven(p.comp, "freq_hz") {
        let mags = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["magnetic"],
            &["mag_domain_axi", "mag_domain_2d", "mag_domain_3d", "mag_winding"],
        );
        for mc in &mags {
            if let Some(f) = analysis_map::eval_explicit_num(p.project, p.case, mc, "freq")
                && f >= 50.0
            {
                freq_hz = f;
                break;
            }
        }
    }

    let cfg = InductionQuenchConfig {
        radius,
        length: len,
        nr,
        nz,
        freq_hz,
        h_surface: p.num("h_surface")?.max(1.0),
        coil_width: p.num("coil_width")?.max(1e-3),
        z_start: 0.5 * len,
        scan_speed: p.num("scan_speed")?.max(0.0),
        t_heat: p.num("t_heat")?.max(1e-3),
        t_quench: p.num("t_quench")?.max(1e-3),
        dt: p.num("dt")?.clamp(1e-4, 1.0),
        h_air,
        h_quench,
        t_init,
        t_quench_fluid,
        emissivity: 0.75,
        trailing_quench_offset: None,
        nonlinear_bh: p.boolean("nonlinear_bh"),
    };
    let solver = InductionQuenchSolver { mat, cfg: cfg.clone() };
    let r = solver.solve()?;

    let t_hist: Vec<f64> = r.history.iter().map(|h| h.0).collect();
    let t_surf: Vec<f64> = r.history.iter().map(|h| h.1).collect();
    let t_core: Vec<f64> = r.history.iter().map(|h| h.2).collect();
    let delta_h: Vec<f64> = r.history.iter().map(|h| h.3).collect();
    let mart_h: Vec<f64> = r.history.iter().map(|h| h.4).collect();
    push_series(res, &comp, "T_surface", "K", &t_hist, &t_surf);
    push_series(res, &comp, "T_core", "K", &t_hist, &t_core);
    push_series(res, &comp, "skin_depth", "m", &t_hist, &delta_h);
    push_series(res, &comp, "martensite_surface", "-", &t_hist, &mart_h);

    let mid_j = nz / 2;
    let off = mid_j * nr;
    let r_slice = &r.r_centers;
    let peak_mid = &r.temp_peak_k[off..off + nr];
    let fm_mid = &r.f_martensite[off..off + nr];
    let hrc_mid = &r.hardness_hrc[off..off + nr];
    let hv_mid = &r.hardness_hv[off..off + nr];

    let surf_fm = *fm_mid.last().unwrap_or(&0.0);
    let surf_hrc = *hrc_mid.last().unwrap_or(&0.0);
    let surf_hv = *hv_mid.last().unwrap_or(&0.0);
    let peak_surf_t = *peak_mid.last().unwrap_or(&cfg.t_init);
    let rel_bal = (r.energy_induced_j - r.energy_lost_j - r.energy_stored_j).abs()
        / r.energy_induced_j.abs().max(1.0);

    push_scalar(res, &comp, "delta_cold", "m", r.delta_cold_m);
    push_scalar(res, &comp, "delta_hot", "m", r.delta_hot_m);
    push_scalar(res, &comp, "case_depth_fM50", "m", r.case_depth_m);
    push_scalar(res, &comp, "case_depth_hrc50", "m", r.case_depth_hrc50_m);
    push_scalar(res, &comp, "surface_martensite", "-", surf_fm);
    push_scalar(res, &comp, "surface_hardness_hrc", "HRC", surf_hrc);
    push_scalar(res, &comp, "surface_hardness_hv", "HV", surf_hv);
    push_scalar(res, &comp, "peak_surface_temp", "K", peak_surf_t);
    push_scalar(res, &comp, "energy_balance_rel_err", "-", rel_bal);

    for (cname, unit, yv) in [
        ("Martensite fraction vs radius", "-", fm_mid),
        ("Hardness HRC vs radius", "HRC", hrc_mid),
        ("Peak temperature vs radius", "K", peak_mid),
    ] {
        res.curves.push(Curve {
            comp: comp.clone(),
            name: cname.into(),
            x_name: "Radius r".into(),
            x_unit: "m".into(),
            unit: unit.into(),
            x: r_slice.clone(),
            y: yv.to_vec(),
            log_x: false,
            log_y: false,
            domain: CurveDomain::Other,
        });
    }

    // Cross-section polar disk FieldResult
    let n_th = 32usize;
    let mut verts = Vec::with_capacity(nr * n_th);
    let mut val_t = Vec::with_capacity(nr * n_th);
    let mut val_fm = Vec::with_capacity(nr * n_th);
    let mut val_hrc = Vec::with_capacity(nr * n_th);
    for (i, &ri) in r_slice.iter().enumerate() {
        for k in 0..n_th {
            let th = 2.0 * PI * k as f64 / n_th as f64;
            verts.push([(ri * th.cos()) as f32, (ri * th.sin()) as f32, 0.0]);
            val_t.push([peak_mid[i] as f32, 0.0]);
            val_fm.push([fm_mid[i] as f32, 0.0]);
            val_hrc.push([hrc_mid[i] as f32, 0.0]);
        }
    }
    let mut tris = Vec::new();
    for i in 0..nr.saturating_sub(1) {
        for k in 0..n_th {
            let kn = (k + 1) % n_th;
            let a = (i * n_th + k) as u32;
            let b = (i * n_th + kn) as u32;
            let c = ((i + 1) * n_th + kn) as u32;
            let d = ((i + 1) * n_th + k) as u32;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    let outer = nr - 1;
    let lines: Vec<[[f32; 3]; 2]> = (0..n_th)
        .map(|k| [verts[outer * n_th + k], verts[outer * n_th + (k + 1) % n_th]])
        .collect();
    for (fname, unit, vals) in [
        ("Peak Temperature", "K", val_t),
        ("Martensite Fraction", "-", val_fm),
        ("Hardness HRC", "HRC", val_hrc),
    ] {
        res.fields.push(FieldResult {
            comp: comp.clone(),
            name: fname.into(),
            unit: unit.into(),
            freqs: vec![cfg.t_heat + cfg.t_quench],
            verts: verts.clone(),
            tris: tris.clone(),
            kinds: vec![0; tris.len()],
            lines: lines.clone(),
            values: vec![vals],
            ..Default::default()
        });
    }

    log(format!(
        "{comp}: case depth (fM>=0.5)={:.2} mm, HRC50={:.2} mm, surf HRC={surf_hrc:.1}, fM={surf_fm:.3}, delta_cold={:.2} mm -> delta_hot={:.2} mm",
        r.case_depth_m * 1e3,
        r.case_depth_hrc50_m * 1e3,
        r.delta_cold_m * 1e3,
        r.delta_hot_m * 1e3,
    ));
    Ok(())
}

fn run_moving_source_standalone(
    p: &P<'_>,
    t_end_hint_s: f64,
    res: &mut CaseResult,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.clone();
    let src = heat_source_from_component(p, t_end_hint_s)?;
    let mat = WeldMaterial::structural_steel_s355();
    let speed = p.num("speed")?.max(1e-5);
    let a = p.num("a")?.max(1e-5);
    let t_end = src.waypoints.last().map(|w| w.t_s).unwrap_or(1.0).max(1e-3);
    let n_pts = 41usize;
    let mut times = Vec::with_capacity(n_pts);
    let mut powers = Vec::with_capacity(n_pts);
    let mut xs = Vec::with_capacity(n_pts);
    let mut ys = Vec::with_capacity(n_pts);
    let mut zs = Vec::with_capacity(n_pts);
    for k in 0..n_pts {
        let t = t_end * k as f64 / (n_pts - 1) as f64;
        let st = src.evaluate_at(t);
        times.push(t);
        powers.push(st.power_eff_w);
        xs.push(st.pos_m[0]);
        ys.push(st.pos_m[1]);
        zs.push(st.pos_m[2]);
    }
    push_series(res, &comp, "active_power", "W", &times, &powers);
    push_series(res, &comp, "torch_x", "m", &times, &xs);
    push_series(res, &comp, "torch_y", "m", &times, &ys);
    push_series(res, &comp, "torch_z", "m", &times, &zs);

    let p_nom = powers.iter().copied().fold(0.0_f64, f64::max);
    let win = process_window_map(&mat, &[p_nom], &[speed], src.efficiency, a, 0.5 * a, 293.15);
    let cell = &win[0];
    let t_85_ref = rosenthal_3d_t85(src.efficiency * p_nom, speed, mat.k(973.15), 293.15);
    push_scalar(res, &comp, "active_path_length", "m", src.active_path_length_m());
    push_scalar(res, &comp, "rosenthal_t85", "s", t_85_ref);
    push_scalar(res, &comp, "eagar_tsai_melt_depth", "m", cell.melt_depth_m);
    push_scalar(res, &comp, "eagar_tsai_melt_width", "m", cell.melt_width_m);
    log(format!(
        "{comp}: active length={:.2} mm, P_max={p_nom:.0} W, Rosenthal t_85={t_85_ref:.2} s, melt depth={:.2} mm ({})",
        src.active_path_length_m() * 1e3,
        cell.melt_depth_m * 1e3,
        cell.regime.as_str(),
    ));
    Ok(())
}
