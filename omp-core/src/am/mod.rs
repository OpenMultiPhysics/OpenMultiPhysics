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
mod supports;
pub mod weld_birth;

pub use induction_quench::{
    CurieMaterial, InductionQuenchConfig, InductionQuenchResult, InductionQuenchSolver, koistinen_marburger, skin_depth,
};
pub use lpbf_inherent_strain::{
    CompensationStep, InherentStrain, Lpbf2dResult, Lpbf2dSolver, Lpbf3dMesh, Lpbf3dResult, Lpbf3dSolver, LpbfMaterial,
    RecoaterClearanceReport,
};
use weld_birth::weld_mesh_surface;
pub use weld_birth::{
    ProcessRegime, ProcessWindowCell, TorchState, WeldBirthSolver, WeldBondedInterface, WeldElemKind, WeldElems,
    WeldHeatSource, WeldHeatSourceKind, WeldHistoryPoint, WeldMaterial, WeldMesh3d, WeldProcessConfig,
    WeldProcessResult, WeldSnapshot, WeldWaypoint, eagar_tsai_3d_temperature, j2_radial_return, process_window_map,
    rosenthal_3d_t85, rosenthal_3d_temperature,
};

use crate::comp_def::{Cat, CompDef, Dim, Domain, Physics, Side, interface};
use crate::exec::STOPPED;
use crate::issue::Issue;
use crate::model::{Component, FnSpec, Project, StudyKind};
use crate::params::P;
use crate::pde::solid::mat::PlaneKind;
use crate::pde::solid::mesh2d::{ElemKind, Mesh2d};
use crate::result::{ChannelMeta, Curve, CurveDomain};
use crate::run::CaseResult;
use crate::validate::analysis_map;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

pub const WELD_PROCESS: &str = "weld_process";
pub const AM_LPBF: &str = "am_lpbf";
pub const AM_QUENCH: &str = "am_quench";
pub const HEAT_SOURCE_MOVING: &str = "heat_source_moving";

/// All AM and welding component kinds.
pub const KINDS: &[&str] = &[WELD_PROCESS, AM_LPBF, AM_QUENCH, HEAT_SOURCE_MOVING];

const WELD_MATERIALS: &[&str] =
    &["S355 structural steel", "316L stainless steel", "Ti-6Al-4V", "Inconel 718", "Al 6061"];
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

/// Whether `c` is a `weld_process` wired to a live thermal or thermo-elastic FE part in a Transient
/// study (depositing a moving Goldak / Gaussian heat source directly onto the Chrono FE mesh so
/// thermal expansion drives real-time weld distortion and residual stress).
///
/// Legacy standalone J2 element-birth models that pair `fe_solid` + `heat_source_moving` +
/// `weld_process` (as model-map parameter imports) remain on the standalone `WeldBirthSolver` path
/// when a separate `heat_source_moving` component is also wired onto the same workpiece.
pub fn is_live_weld_fe(p: &Project, c: &Component) -> bool {
    if c.kind != WELD_PROCESS || p.study.kind != StudyKind::Transient {
        return false;
    }
    let parts = analysis_map::connected_by_kinds(p, c.id, &["part"], &["fe_solid", "fe_shell"]);
    if parts.is_empty() {
        return false;
    }
    let has_thermal_fe = parts.iter().any(|part| {
        let pp = P { comp: part, project: p, case: 0 };
        let phys = pp.choice("physics").to_ascii_lowercase();
        phys.contains("thermo") || phys.contains("thermal")
    });
    if !has_thermal_fe {
        return false;
    }
    analysis_map::connected_by_kinds(p, c.id, &["part"], &[HEAT_SOURCE_MOVING]).is_empty()
}

/// Whether `p` contains at least one live Chrono-FE-coupled `weld_process`.
pub fn has_live_weld_fe(p: &Project) -> bool {
    p.components.iter().any(|c| is_live_weld_fe(p, c))
}

/// Whether FE part `fe_id` is wired to a live Chrono-FE-coupled `weld_process` (and therefore must
/// be assembled into Chrono FEA rather than skipped as an AM-standalone parameter import).
pub fn is_fe_wired_to_live_weld(p: &Project, fe_id: u32) -> bool {
    p.components.iter().any(|c| {
        is_live_weld_fe(p, c)
            && analysis_map::connected_by_kinds(p, c.id, &["part"], &["fe_solid", "fe_shell"])
                .iter()
                .any(|part| part.id == fe_id)
    })
}

/// Whether the model contains any self-contained AM/welding process component (`weld_process` in
/// standalone mode, `am_lpbf`, `am_quench`) that runs via the Rust AM solver even when paired with
/// Chrono bodies.
pub fn has_standalone_am(p: &Project) -> bool {
    p.components.iter().any(|c| {
        matches!(c.kind.as_str(), AM_LPBF | AM_QUENCH) || (c.kind == WELD_PROCESS && !is_live_weld_fe(p, c))
    })
}

/// Whether the model is driven exclusively by standalone AM / welding components (either standalone
/// or with workpiece FE parts, moving heat sources, supports, thermal BCs, and magnetic coils wired
/// to `weld_process` / `am_lpbf` / `am_quench` on the model map, with no unrelated Chrono bodies and
/// no live Chrono-FE-coupled `weld_process`).
pub fn am_only(p: &Project) -> bool {
    if has_live_weld_fe(p) {
        return false;
    }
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
        WELD_PROCESS => {
            "3D staggered thermo-elastoplastic welding process simulation with quiet element birth.\n\n\
- Heat source: moving 3D Goldak (1984) double-ellipsoid or Gaussian surface source along a piecewise-linear 3D path (supporting arc-loss power drops and interpass pauses).\n\
- Thermal step: temperature-dependent k(T) and cp(T), smooth enthalpy latent heat L_f across [T_solidus, T_liquidus], free-surface convection and Stefan-Boltzmann radiation.\n\
- Mechanical step: 3D small-strain J2 radial-return elastoplasticity (E(T), sigma_y(T), alpha(T), linear isotropic hardening H) with solidification thermal-strain reset at T_solidus.\n\
- Restraint: a fixed_support wired to the workpiece part (face from its geometry interface) clamps the selected nodes; without one the Clamping restraint choice applies.\n\
- Outputs: T_max, T_weld, melt_length (and unmelted arc-loss gap), t_85 cooling time, fusion depth/width, distortion, von Mises stress, and full 3D nodal FE fields."
        }
        AM_LPBF => {
            "Layer-by-layer LPBF additive manufacturing inherent-strain FEM solver (Keller & Ploshikhin 2014; Liang et al. 2018).\n\n\
- Activation: incremental layer-by-layer element birth with anisotropic inherent plastic strain, followed by sacrificial support removal (springback).\n\
- Diagnostics: per-layer upward curl vs. powder-layer thickness for recoater-blade collision screening, plus iterative fixed-point pre-distortion compensation."
        }
        AM_QUENCH => {
            "Coupled axisymmetric induction heating and spray quench heat-treatment solver.\n\n\
- Electromagnetics & Curie shift: skin-depth attenuation delta(T, H) dropping permeability sharply above T_Curie, shifting eddy heating inward.\n\
- Phase transformation: austenitization above Ac1/Ac3 followed by Koistinen-Marburger (1959) martensite transformation and Blondeau (1975) HV/HRC hardness."
        }
        HEAT_SOURCE_MOVING => {
            "Moving 3D Goldak double-ellipsoid / Gaussian surface welding or laser heat source.\n\n\
- Wire to a thermal FE part as a spatially tracked heat load, or run standalone for Rosenthal (1946) / Eagar-Tsai (1983) single-bead thermal window sizing."
        }
        _ => "",
    }
}

/// Per-attribute help overrides for the AM/welding domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for AM/welding kinds.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    let n = notes(kind);
    (!n.is_empty()).then_some(n)
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `weld_process`.
    pub struct WeldProcessParams {
        material: choice("Alloy", "Material", WELD_MATERIALS, WELD_MATERIALS[0])
            .help("Alloy preset supplying temperature-dependent thermal conductivity k(T), specific heat cp(T), latent heat, Young's modulus E(T), yield strength, and thermal expansion."),
        elem_kind: choice("Element type", "Mesh", WELD_ELEMS, WELD_ELEMS[0])
            .help("3D finite-element topology for the weld plate mesh: structured Hex8 bricks (supports quiet bead birth) or Tet4 tetrahedra."),
        length: num("Plate length (x)", "Mesh", "m", 0.080)
            .help("Workpiece plate length along the x welding travel direction [m]. Overridden by a wired FE part's bounding box when not parameter-driven."),
        width: num("Plate width (y)", "Mesh", "m", 0.040)
            .help("Workpiece plate width transverse to the weld seam along y [m]. Overridden by a wired FE part's bounding box when not parameter-driven."),
        thickness: num("Plate thickness (z)", "Mesh", "m", 0.006)
            .help("Workpiece plate thickness along z [m]. Overridden by a wired FE part's bounding box when not parameter-driven."),
        bead_birth: boolean("Quiet bead birth", "Mesh", true)
            .help("Deposit weld-bead elements sequentially behind the torch with solidification strain reset at T_solidus"),
        bead_width: num("Bead width", "Mesh", "m", 0.006)
            .when("bead_birth", &["true"])
            .help("Transverse width of the deposited weld reinforcement bead [m] when quiet bead birth is enabled on Hex8 meshes."),
        bead_height: num("Bead height", "Mesh", "m", 0.002)
            .when("bead_birth", &["true"])
            .help("Crown height of the deposited weld bead above the base plate [m]; also sets the torch vertical reference position."),
        nx: int("Elements along x", "Mesh", 16)
            .help("Number of finite elements along the plate length x (clamped to 2..64). Finer resolution improves melt-pool and thermal-gradient accuracy."),
        ny: int("Elements along y", "Mesh", 8)
            .help("Number of finite elements across the plate width y (clamped to 2..32)."),
        nz: int("Plate layers along z", "Mesh", 3)
            .help("Number of finite-element layers through the base-plate thickness z (clamped to 1..16)."),
        heat_model: choice("Heat source", "Source", HEAT_MODELS, HEAT_MODELS[0])
            .help("Spatial heat-input distribution: volumetric Goldak (1984) double-ellipsoid or 2D Gaussian surface heat flux."),
        power: num("Torch power Q", "Source", "W", 2400.0)
            .help("Nominal gross arc or laser power Q [W] before absorptivity scaling (effective power is eta * Q)."),
        eta: num("Absorptivity η", "Source", "-", 0.80)
            .help("Process thermal efficiency / absorptivity eta in (0, 1] multiplying gross torch power (typically 0.7-0.85 for GMAW/GTAW, 0.3-0.7 for conduction-mode laser)."),
        speed: num("Travel speed v", "Source", "m/s", 0.008)
            .help("Torch travel speed v along the weld path [m/s]. Sets heat input per unit length (eta * Q / v) and cooling time t_85."),
        a: num("Pool half-width b", "Source", "m", 0.003)
            .help("Transverse half-width b of the Goldak double-ellipsoid melt pool [m], or the Gaussian surface beam radius [m]."),
        b: num("Pool depth c", "Source", "m", 0.0025)
            .help("Penetration depth semi-axis c of the Goldak double-ellipsoid heat source [m]."),
        c_f: num("Front half-length a_f", "Source", "m", 0.002)
            .when("heat_model", &HEAT_MODELS[..1])
            .help("Front longitudinal semi-axis a_f of the Goldak double-ellipsoid ahead of the torch center [m]."),
        c_r: num("Rear half-length a_r", "Source", "m", 0.006)
            .when("heat_model", &HEAT_MODELS[..1])
            .help("Rear longitudinal semi-axis a_r of the Goldak double-ellipsoid trailing the torch center [m] (typically 2-4 times a_f)."),
        f_f: num("Front heat fraction f_f", "Source", "-", 0.6)
            .when("heat_model", &HEAT_MODELS[..1])
            .help("Rear heat fraction f_r = 2 - f_f automatically satisfies f_f + f_r = 2"),
        arc_dropout: boolean("Simulate arc-loss dropout", "Source", false)
            .help("When enabled, zeroes torch power between the dropout start and end path fractions to test lack-of-fusion gap detection."),
        dropout_frac_start: num("Dropout start fraction", "Source", "-", 0.40)
            .when("arc_dropout", &["true"])
            .help("Normalized weld-path fraction in [0.05, 0.90] where simulated arc power drops to zero."),
        dropout_frac_end: num("Dropout end fraction", "Source", "-", 0.60)
            .when("arc_dropout", &["true"])
            .help("Normalized weld-path fraction in (start, 0.98] where simulated arc power resumes."),
        waypoints: text("Custom waypoints (t,x,y,z,nx,ny,nz,P;...)", "Source", "")
            .help("Optional semicolon-separated piecewise-linear torch waypoints (s, m, -, W)"),
        t_init: num("Initial temperature", "Boundary & Time", "K", 293.15)
            .help("Initial uniform plate and ambient preheat temperature [K]."),
        h_conv: num("Air convection h", "Boundary & Time", "W/(m²·K)", 20.0)
            .help("Free-surface convective heat transfer coefficient to ambient air [W/(m²·K)] applied on exposed plate faces."),
        h_fixture: num("Bottom clamp heat sink h", "Boundary & Time", "W/(m²·K)", 250.0)
            .help("Contact heat transfer coefficient to the backing plate or clamping fixture on the bottom face [W/(m²·K)]."),
        clamp_mode: choice("Clamping restraint", "Boundary & Time", WELD_CLAMPS, WELD_CLAMPS[0])
            .help("Mechanical fixture restraining rigid-body motion and controlling welding distortion and residual stress. Used only while no fixed_support is wired to the workpiece part: a wired fixed_support (its face from the geometry interface it is wired to, its cx / cy / cz flags) replaces this choice, and a warning is logged when the two disagree."),
        t_cool: num("Post-weld cooling time", "Boundary & Time", "s", 4.0)
            .help("Additional cooling duration [s] simulated after the torch finishes its travel path so thermal contraction and residual stress develop."),
        dt: num("Time step dt", "Boundary & Time", "s", 0.25)
            .help("Implicit staggered thermo-mechanical time step [s] (clamped to 1e-3..10 s). Smaller steps resolve fast torch motion and solidification."),
        record_frames: boolean("Store transient field frames", "Output", true)
            .help("Save time-indexed 3D temperature, displacement, and von Mises stress snapshots for playback in the field viewer; disable to store only the final state."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `am_lpbf`.
    pub struct AmLpbfParams {
        material: choice("Alloy", "Material", LPBF_MATERIALS, LPBF_MATERIALS[0])
            .help("Additive alloy preset providing elastic modulus E, Poisson's ratio, and CTE for the inherent-strain FEM build simulation."),
        dim: choice("Formulation", "Model", LPBF_DIMS, LPBF_DIMS[0])
            .help("Structural FEM dimensionality: full 3D Hex8 brick mesh or fast 2D Q4 plane-strain / plane-stress cross-section."),
        specimen: choice("Geometry", "Model", LPBF_SPECIMENS, LPBF_SPECIMENS[0])
            .help("Build specimen configuration: Cantilever overhang (benchmark for support-release springback) or Solid prism anchored across its full base."),
        length: num("Part length L", "Geometry", "m", 0.040)
            .help("Build part length along x [m]. Overridden by a wired FE part's bounding box when not parameter-driven."),
        width: num("Part width W", "Geometry", "m", 0.008)
            .when("dim", &LPBF_DIMS[..1])
            .help("Build part width along y [m] (3D Hex8 formulation only)."),
        height: num("Part height H", "Geometry", "m", 0.012)
            .help("Total build height along the vertical build direction z [m]."),
        nx: int("Elements along length", "Mesh", 16)
            .help("Number of finite elements along the part length x (clamped to 4..64)."),
        ny: int("Elements along width", "Mesh", 2)
            .when("dim", &LPBF_DIMS[..1])
            .help("Number of finite elements along the part width y in 3D Hex8 builds (clamped to 1..16)."),
        n_layers: int("Activated build layers", "Mesh", 4)
            .help("Number of lumped super-layers activated sequentially in the inherent-strain FEM build (clamped to 1..32)."),
        layer_thickness: num("Physical powder layer thickness", "Process", "m", 4.0e-5)
            .help("Used to screen upward curl against recoater blade clearance"),
        eps_xx: num("Inherent strain ε*_xx", "Process", "-", -0.004)
            .help("Calibrated inherent plastic strain component along the x scan/length axis [-]; negative values represent thermal shrinkage."),
        eps_yy: num("Inherent strain ε*_yy", "Process", "-", -0.002)
            .help("Calibrated inherent plastic strain component along the y transverse axis [-]; negative values represent thermal shrinkage."),
        eps_zz: num("Inherent strain ε*_zz", "Process", "-", -0.001)
            .help("Calibrated inherent plastic strain component along the vertical z build direction [-]."),
        release_supports: boolean("Release sacrificial overhang supports", "Process", true)
            .when("specimen", &LPBF_SPECIMENS[..1])
            .help("Remove sacrificial support elements and vertical base restraints under the cantilever overhang after build completion to compute springback."),
        compensate: boolean("Run pre-distortion compensation", "Compensation", true)
            .help("Iteratively update the nominal CAD mesh in the opposite direction of predicted distortion so the built part springs back closer to target geometry."),
        comp_iters: int("Compensation iterations", "Compensation", 4)
            .when("compensate", &["true"])
            .help("Maximum fixed-point pre-distortion compensation iterations (clamped to 1..12)."),
        comp_alpha: num("Relaxation factor α", "Compensation", "-", 1.0)
            .when("compensate", &["true"])
            .help("Fixed-point update damping factor alpha in [0.1, 1.5] scaling each geometry compensation step (1.0 = full negative-displacement update)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `am_quench`.
    pub struct AmQuenchParams {
        steel: choice("Steel grade", "Material", QUENCH_STEELS, QUENCH_STEELS[0])
            .help("Hardening steel grade providing Curie temperature, electrical resistivity, Ac1/Ac3 austenitization temperatures, Ms martensite start, and hardness parameters."),
        radius: num("Shaft outer radius R", "Geometry", "m", 0.020)
            .help("Outer radius R of the cylindrical shaft [m]. Overridden by a wired cylindrical FE solid or body when not parameter-driven."),
        length: num("Shaft length L", "Geometry", "m", 0.120)
            .help("Axial length L of the cylindrical shaft [m], used for axial conduction and scanning-coil travel."),
        nr: int("Radial shells", "Mesh", 50)
            .help("Number of axisymmetric radial finite-volume shells from centerline to outer surface (clamped to 8..200); finer spacing resolves thin electromagnetic skin depths."),
        nz: int("Axial slices (1=1D radial, >1=scanning coil)", "Mesh", 1)
            .help("Number of axial slices along the shaft length (clamped to 1..80). Set to 1 for a fast 1D radial cross-section or > 1 for 2D axisymmetric scanning-coil heating."),
        freq_hz: num("Induction frequency f", "Coil", "Hz", 25_000.0)
            .help("Alternating induction coil frequency f [Hz] (minimum 50 Hz). Higher frequencies decrease electromagnetic skin depth delta and produce shallower hardened cases."),
        h_surface: num("Surface magnetic field H_s", "Coil", "A/m", 1.8e5)
            .help("Peak tangential magnetic field strength H_s imposed at the shaft outer surface under the coil [A/m]; induced eddy-current heating scales with H_s²."),
        coil_width: num("Coil axial width", "Coil", "m", 0.020)
            .help("Active axial width of the induction heating coil [m] over which H_s is applied in 2D axisymmetric (nz > 1) runs."),
        scan_speed: num("Axial scan speed", "Coil", "m/s", 0.0)
            .help("Axial traverse velocity of the induction coil along the shaft [m/s] (0 = stationary single-shot heating)."),
        nonlinear_bh: boolean("Nonlinear B(H,T) saturation", "Coil", false)
            .help("Enable field- and temperature-dependent ferromagnetic B(H, T) saturation permeability instead of a constant sub-Curie permeability."),
        t_heat: num("Heating time", "Schedule", "s", 3.0)
            .help("Duration of energized induction heating [s] before power is switched off and spray quenching begins."),
        t_quench: num("Quench time", "Schedule", "s", 5.0)
            .help("Duration of post-heating spray quenching [s] during which austenite transforms to martensite below Ms."),
        dt: num("Time step dt", "Schedule", "s", 0.01)
            .help("Time-integration step size [s] (clamped to 1e-4..1 s) for the coupled eddy-heating and cooling transient."),
        h_air: num("Air convection h", "Cooling", "W/(m²·K)", 20.0)
            .help("Surface convective heat transfer coefficient in ambient air during the induction heating stage [W/(m²·K)]."),
        h_quench: num("Spray quench h", "Cooling", "W/(m²·K)", 8000.0)
            .help("Surface convective heat transfer coefficient during spray quenching [W/(m²·K)] (typically 3000-15000 W/(m²·K) for water/polymer sprays)."),
        t_init: num("Initial temperature", "Cooling", "K", 293.15)
            .help("Initial uniform shaft temperature before induction heating begins [K]."),
        t_quench_fluid: num("Quenchant temperature", "Cooling", "K", 293.15)
            .help("Bulk temperature of the spray quench medium [K]."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `heat_source_moving`.
    pub struct HeatSourceMovingParams {
        heat_model: choice("Heat source model", "Source", HEAT_MODELS, HEAT_MODELS[0])
            .help("Spatial heat-input model: volumetric Goldak (1984) double-ellipsoid or 2D Gaussian surface flux."),
        power: func("Torch power P(t)", "Source", "time [s]", "W", FnSpec::Const { v: 2400.0 })
            .help("Time-varying gross torch or laser power P(t) [W] before absorptivity scaling (effective power is eta * P(t))."),
        eta: num("Absorptivity η", "Source", "-", 0.80)
            .help("Thermal efficiency / absorptivity eta in (0, 1] multiplying torch power P(t)."),
        speed: num("Travel speed v", "Trajectory", "m/s", 0.008)
            .help("Constant torch travel speed v [m/s] along the straight segment from start_pos to end_pos when custom waypoints are empty."),
        start_pos: vec3("Start position", "Trajectory", "m", [0.010, 0.020, 0.006])
            .help("Starting 3D coordinates (x, y, z) [m] of the torch path when custom waypoints are not provided."),
        end_pos: vec3("End position", "Trajectory", "m", [0.070, 0.020, 0.006])
            .help("Ending 3D coordinates (x, y, z) [m] of the torch path when custom waypoints are not provided."),
        up: vec3("Torch normal (+up)", "Trajectory", "-", [0.0, 0.0, 1.0])
            .help("Unit surface-normal vector pointing away from the workpiece (+up) to orient the melt-pool depth axis."),
        a: num("Pool half-width b", "Goldak", "m", 0.003)
            .help("Transverse half-width b of the Goldak double-ellipsoid [m], or beam radius [m] for the Gaussian surface model."),
        b: num("Pool depth c", "Goldak", "m", 0.0025)
            .help("Penetration depth semi-axis c of the Goldak double-ellipsoid [m]."),
        c_f: num("Front half-length a_f", "Goldak", "m", 0.002)
            .when("heat_model", &HEAT_MODELS[..1])
            .help("Front longitudinal semi-axis a_f of the Goldak double-ellipsoid ahead of the torch [m]."),
        c_r: num("Rear half-length a_r", "Goldak", "m", 0.006)
            .when("heat_model", &HEAT_MODELS[..1])
            .help("Rear longitudinal semi-axis a_r of the Goldak double-ellipsoid behind the torch [m]."),
        f_f: num("Front heat fraction f_f", "Goldak", "-", 0.6)
            .when("heat_model", &HEAT_MODELS[..1])
            .help("Rear heat fraction f_r = 2 - f_f"),
        waypoints: text("Optional waypoints (t,x,y,z,nx,ny,nz,P;...)", "Trajectory", "")
            .help("Overrides start/end straight path when non-empty"),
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
            description: "3D moving Goldak double-ellipsoid / Gaussian welding process solver. Wire 'part' to a thermal or thermo-elastic FE part in a Transient study for live moving-source heat deposition and real-time thermal-strain distortion inside Chrono FEA; or leave unwired (or pair with a separate heat_source_moving) for the standalone staggered 3D Tet4/Hex8 quiet element-birth J2 thermo-elastoplastic welding study. In the standalone study a fixed_support wired to the workpiece part restrains the plate on the face of its geometry interface (it takes precedence over the Clamping restraint choice).",
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("thermal", Domain::Heat, false, Side::Bottom),
            ],
            params: WeldProcessParams::param_defs(),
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
            params: AmLpbfParams::param_defs(),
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
            params: AmQuenchParams::param_defs(),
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
            params: HeatSourceMovingParams::param_defs(),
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
        out.push(WeldWaypoint::new(cols[0], [cols[1], cols[2], cols[3]], [cols[4], cols[5], cols[6]], cols[7]));
    }
    if out.len() < 2 {
        return Err("waypoints must contain at least 2 entries formatted as 't,x,y,z,nx,ny,nz,P; ...'".into());
    }
    for w in out.windows(2) {
        if w[1].t_s < w[0].t_s {
            return Err(
                "waypoint timestamps must be non-decreasing (first column 't' in 't,x,y,z,nx,ny,nz,P; ...')".into()
            );
        }
    }
    Ok(out)
}

/// Penetration depth $d_0$ [m] of the Gaussian surface model: the exponential depth decay of the volumetric load
/// that represents the surface flux, half the beam radius.
pub fn gaussian_penetration_m(radius_m: f64) -> f64 {
    (radius_m * 0.5).max(1e-4)
}

/// Kind id and parameter list of the multiphysics moving heat source loader for `src`, given the node coordinates
/// of the heated part (`nodes`, used by the Gaussian surface model only).
///
/// The Gaussian surface model is the surface flux $q = 2\eta P/(\pi r_0^2)\,e^{-2 r^2/r_0^2}$ (Pavelic et al.,
/// 1969) applied as a thin volumetric load, $q''' = q\,e^{-\zeta/d_0}/d_0$ for the depth $\zeta \ge 0$ below the
/// surface with $d_0$ = [`gaussian_penetration_m`], so that element loads can be assembled. The depth profile
/// integrates to $1 - e^{-H/d_0}$ over a part of thickness $H$ below the torch, so a thin part would lose the
/// remaining fraction beyond its back face. The efficiency handed to the loader is therefore divided by
/// $1 - e^{-H/d_0}$, which makes the heat delivered to the part equal $\eta P$ whenever the spot lies on the surface.
/// $H$ is the extent of the part along $-$up below the path, measured over the nodes within $2 r_0$ of it.
///
/// Heat of the spot that falls beyond a lateral edge of the part (the spot overhangs the part at the start or end of
/// the path, or runs near an edge) is not redistributed: the part receives the share of the beam that actually hits
/// it. The element quadrature (3 points per direction) integrates the load to within about 0.3 % on meshes with
/// element size up to about the beam radius; coarser meshes under-resolve the spot.
pub fn moving_source_loader_params(src: &WeldHeatSource, nodes: &[[f64; 3]]) -> (i32, Vec<f64>) {
    match src.kind {
        WeldHeatSourceKind::GoldakDoubleEllipsoid { a_front_m, a_rear_m, b_half_m, c_depth_m, f_front } => {
            let ff = f_front.unwrap_or_else(|| 2.0 * a_front_m / (a_front_m + a_rear_m).max(1e-12));
            (0i32, vec![a_front_m, a_rear_m, b_half_m, c_depth_m, ff, 2.0 - ff, src.efficiency, 1.0])
        }
        WeldHeatSourceKind::GaussianSurface { radius_m } => {
            let d0 = gaussian_penetration_m(radius_m);
            let depth = part_depth_below_path(&src.waypoints, nodes, 2.0 * radius_m);
            let kept = depth.map_or(1.0, |h| (1.0 - (-h / d0).exp()).max(1e-3));
            (1i32, vec![radius_m, d0, src.efficiency / kept, 1.0])
        }
    }
}

/// Extent [m] of the part below the torch path along $-$up: the largest $(p - x)\cdot \hat{u}$ over the `nodes` whose
/// distance from the path, measured in the plane normal to up, is at most `reach`. `None` without waypoints or nodes
/// near the path.
fn part_depth_below_path(wps: &[WeldWaypoint], nodes: &[[f64; 3]], reach: f64) -> Option<f64> {
    let first = wps.first()?;
    let u = {
        let n = (first.up[0].powi(2) + first.up[1].powi(2) + first.up[2].powi(2)).sqrt();
        if n < 1e-12 { [0.0, 0.0, 1.0] } else { [first.up[0] / n, first.up[1] / n, first.up[2] / n] }
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    // distance from x to the segment p-q in the plane normal to u
    let lateral = |x: [f64; 3], p: [f64; 3], q: [f64; 3]| {
        let drop = |v: [f64; 3]| {
            let c = dot(v, u);
            [v[0] - c * u[0], v[1] - c * u[1], v[2] - c * u[2]]
        };
        let (a, ab) = (drop(sub(x, p)), drop(sub(q, p)));
        let l2 = dot(ab, ab);
        let s = if l2 > 1e-24 { (dot(a, ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let d = [a[0] - s * ab[0], a[1] - s * ab[1], a[2] - s * ab[2]];
        dot(d, d).sqrt()
    };
    let mut depth: Option<f64> = None;
    for x in nodes {
        let near = if wps.len() == 1 {
            lateral(*x, wps[0].pos_m, wps[0].pos_m) <= reach
        } else {
            wps.windows(2).any(|w| lateral(*x, w[0].pos_m, w[1].pos_m) <= reach)
        };
        if near {
            let h = dot(sub(first.pos_m, *x), u);
            depth = Some(depth.map_or(h, |d: f64| d.max(h)));
        }
    }
    depth.filter(|h| *h > 0.0)
}

/// Evaluates an attached `heat_source_moving` component into a [`WeldHeatSource`] (helper shared with `assemble.rs`).
pub fn heat_source_from_component(p: &P<'_>, t_end_hint_s: f64) -> Result<WeldHeatSource, String> {
    let hp = HeatSourceMovingParams::try_read(p)?;
    let model = hp.heat_model;
    let eta = hp.eta.clamp(1e-3, 1.0);
    let speed = hp.speed.max(1e-6);
    let a = hp.a.max(1e-5);
    let b = hp.b.max(1e-5);
    let kind = if model == HEAT_MODELS[1] {
        WeldHeatSourceKind::GaussianSurface { radius_m: a }
    } else {
        WeldHeatSourceKind::GoldakDoubleEllipsoid {
            a_front_m: hp.c_f.max(1e-5),
            a_rear_m: hp.c_r.max(1e-5),
            b_half_m: a,
            c_depth_m: b,
            f_front: Some(hp.f_f.clamp(0.05, 1.95)),
        }
    };
    let wp_str = hp.waypoints;
    let waypoints = if !wp_str.trim().is_empty() {
        parse_waypoints(&wp_str)?
    } else {
        let p0 = hp.start_pos;
        let p1 = hp.end_pos;
        let up = hp.up;
        let dist = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt().max(1e-9);
        let t_travel = (dist / speed).max(1e-4);
        let t_span = t_travel.max(t_end_hint_s.min(t_travel));
        let p_fn = hp.power;
        let n_seg = match p_fn {
            FnSpec::Const { .. } => 2,
            _ => 24,
        };
        let mut pts = Vec::with_capacity(n_seg + 1);
        for k in 0..=n_seg {
            let s = k as f64 / n_seg as f64;
            let t = s * t_span;
            let pos = [p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]), p0[2] + s * (p1[2] - p0[2])];
            pts.push(WeldWaypoint::new(t, pos, up, p_fn.eval(t).max(0.0)));
        }
        pts
    };
    Ok(WeldHeatSource { kind, efficiency: eta, waypoints, max_zeta_above_m: None, normalize_volumetric: false })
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
        .filter(|c| {
            matches!(c.kind.as_str(), AM_LPBF | AM_QUENCH) || (c.kind == WELD_PROCESS && !is_live_weld_fe(project, c))
        })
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
    (0..nn).map(|i| if cnt[i] > 0 { sum[i] / cnt[i] as f64 } else { 0.0 }).collect()
}

/// Translations fixed by the `clamp_mode` choice of `weld_process` on the plate mesh
/// (`x in [0, lx]`, `y in [-ly/2, ly/2]`, `z in [-lz, 0]`), as `(3 * node + axis, 0.0)`.
fn weld_clamp_dofs(mesh: &WeldMesh3d, clamp: &str, lx: f64, ly: f64, lz: f64) -> Vec<(usize, f64)> {
    let mut fixed_dofs = Vec::new();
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
    fixed_dofs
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
    let wp = WeldProcessParams::try_read(p)?;
    let mut mat = match wp.material.as_str() {
        "316L stainless steel" => WeldMaterial::stainless_316l(),
        "Ti-6Al-4V" => WeldMaterial::ti6al4v(),
        "Inconel 718" => WeldMaterial::inconel_718(),
        "Al 6061" => WeldMaterial::aluminum_6061(),
        _ => WeldMaterial::structural_steel_s355(),
    };
    let mut lx = wp.length.max(1e-3);
    let mut ly = wp.width.max(1e-3);
    let mut lz = wp.thickness.max(5e-4);

    // Extract plate dimensions and explicit material overrides from connected fe_solid on 'part'
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell"]);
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

    let nx = (wp.nx as usize).clamp(2, 64);
    let ny = (wp.ny as usize).clamp(2, 32);
    let nz = (wp.nz as usize).clamp(1, 16);
    let bead_birth = wp.bead_birth;
    let use_tet = wp.elem_kind == WELD_ELEMS[1];

    let mut mesh = if bead_birth && !use_tet {
        let bw = wp.bead_width.clamp(1e-4, 0.8 * ly);
        let bh = wp.bead_height.clamp(1e-4, lz);
        let ny_half = (ny / 2).max(1);
        WeldMesh3d::structured_hex8_plate_with_bead(lx, ly, lz, nx, ny_half, nz, bw, bh)
    } else if use_tet {
        WeldMesh3d::structured_tet4_plate(lx, ly, lz, nx, ny, nz)
    } else {
        WeldMesh3d::structured_hex8_plate(lx, ly, lz, nx, ny, nz)
    };

    let mut power = wp.power.max(0.0);
    let mut eta = wp.eta.clamp(1e-3, 1.0);
    let mut speed = wp.speed.max(1e-5);
    let mut a = wp.a.max(1e-5);
    let mut b = wp.b.max(1e-5);
    let mut c_f = wp.c_f.max(1e-5);
    let mut c_r = wp.c_r.max(1e-5);
    let mut f_f = wp.f_f.clamp(0.05, 1.95);
    let mut heat_model_str = wp.heat_model;
    let mut wp_str = wp.waypoints;

    // Extract arc/laser parameters from connected heat_source_moving (respecting Value::Param)
    let moving_srcs = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &[HEAT_SOURCE_MOVING]);
    if let Some(src_c) = moving_srcs.first() {
        let ps = P { comp: src_c, project: p.project, case: p.case };
        if !analysis_map::is_param_driven(p.comp, "power") && analysis_map::has_non_default_param(src_c, "power") {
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

    let bead_h = if bead_birth && !use_tet { wp.bead_height.max(1e-4) } else { 0.0 };
    let z_torch = bead_h;
    let mut source = if !wp_str.trim().is_empty() {
        WeldHeatSource {
            kind: heat_kind,
            efficiency: eta,
            waypoints: parse_waypoints(&wp_str)?,
            max_zeta_above_m: None,
            normalize_volumetric: false,
        }
    } else if wp.arc_dropout {
        let x0 = 0.08 * lx;
        let x3 = 0.92 * lx;
        let f_s = wp.dropout_frac_start.clamp(0.05, 0.9);
        let f_e = wp.dropout_frac_end.clamp(f_s + 0.02, 0.98);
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

    // Mechanical restraint (plate z in [-lz, 0], y in [-ly/2, ly/2]): `fixed_support` components wired to the
    // workpiece part win over the `clamp_mode` attribute, which stays the restraint of an unsupported plate.
    let clamp = wp.clamp_mode.as_str();
    let legacy_dofs = weld_clamp_dofs(&mesh, clamp, lx, ly, lz);
    let scan = supports::collect(p.project, p.case, &parts, &mesh.nodes, [0.0, -0.5 * ly, -lz], [lx, 0.5 * ly, 0.0]);
    for note in &scan.notes {
        log(format!("{comp}: warning: fixed_support {note}"));
    }
    let fixed_dofs = if scan.dofs.is_empty() {
        if !scan.wired.is_empty() {
            log(format!(
                "{comp}: warning: wired fixed_support ({}) restrains no node of the weld mesh; using clamp_mode '{clamp}' instead",
                scan.wired.join(", ")
            ));
        }
        legacy_dofs
    } else {
        let free = supports::free_rigid_modes(&mesh.nodes, &scan.dofs);
        if free > 0 {
            return Err(format!(
                "{comp}: the wired fixed_support ({}) leave {free} of 6 rigid-body modes of the workpiece free; fix a face in all three directions or add supports so that the plate cannot translate or rotate",
                scan.wired.join(", ")
            ));
        }
        let explicit_clamp =
            analysis_map::is_param_driven(p.comp, "clamp_mode") || analysis_map::has_non_default_param(p.comp, "clamp_mode");
        let ids = |v: &[(usize, f64)]| v.iter().map(|d| d.0).collect::<Vec<_>>();
        if explicit_clamp && ids(&legacy_dofs) != ids(&scan.dofs) {
            log(format!(
                "{comp}: warning: clamp_mode '{clamp}' is ignored because fixed_support ({}) is wired to the workpiece and restrains {} nodes ({} translations); the wired support takes precedence",
                scan.wired.join(", "),
                scan.n_nodes,
                scan.dofs.len()
            ));
        }
        log(format!(
            "{comp}: mechanical restraint from fixed_support ({}): {} nodes, {} translations fixed",
            scan.wired.join(", "),
            scan.n_nodes,
            scan.dofs.len()
        ));
        scan.dofs
    };

    let mut t_init = wp.t_init;
    let mut t_amb = t_init;
    let mut h_conv = wp.h_conv.max(0.0);
    let mut h_fix = wp.h_fixture.max(0.0);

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
        && let Some(tv) = temp_bcs.iter().find_map(|tc| analysis_map::eval_comp_temp(p.project, p.case, tc))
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
        t_end_s: t_travel + wp.t_cool.max(0.1),
        dt_s: wp.dt.clamp(1e-3, 10.0),
        fixed_dofs,
        fixed_temps: Vec::new(),
        max_newton_iters: 20,
        mech_rel_tol: 1e-6,
        store_snapshots: wp.record_frames,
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

    // 3D FE Visual::Mesh + time-series Snapshot frames for the 3D viewer (instead of acoustic res.fields)
    let (_verts, tris, _lines) = weld_mesh_surface(&mesh);
    let last_t = *times.last().unwrap_or(&0.0);
    let mut snap_frames: Vec<(f64, Vec<[f32; 4]>, Vec<f32>)> = Vec::new();
    if !wr.snapshots.is_empty() {
        for s in &wr.snapshots {
            let mut mp_pts = Vec::with_capacity(mesh.nodes.len());
            for (i, x0) in mesh.nodes.iter().enumerate() {
                let ux = s.u_m.get(3 * i).copied().unwrap_or(0.0);
                let uy = s.u_m.get(3 * i + 1).copied().unwrap_or(0.0);
                let uz = s.u_m.get(3 * i + 2).copied().unwrap_or(0.0);
                let tk = s.temp_k.get(i).copied().unwrap_or(t_init);
                mp_pts.push([(x0[0] + ux) as f32, (x0[1] + uy) as f32, (x0[2] + uz) as f32, tk as f32]);
            }
            let vm_n: Vec<f32> = s.vm_stress_node_pa.iter().map(|&v| v as f32).collect();
            snap_frames.push((s.t_s, mp_pts, vm_n));
        }
    } else {
        let mp_t0: Vec<[f32; 4]> =
            mesh.nodes.iter().map(|x0| [x0[0] as f32, x0[1] as f32, x0[2] as f32, t_init as f32]).collect();
        let vm_zero = vec![0.0_f32; mesh.nodes.len()];
        let mut mp_end = Vec::with_capacity(mesh.nodes.len());
        for (i, x0) in mesh.nodes.iter().enumerate() {
            let ux = wr.u_final_m.get(3 * i).copied().unwrap_or(0.0);
            let uy = wr.u_final_m.get(3 * i + 1).copied().unwrap_or(0.0);
            let uz = wr.u_final_m.get(3 * i + 2).copied().unwrap_or(0.0);
            let tk = wr.temp_final_k.get(i).copied().unwrap_or(t_init);
            mp_end.push([(x0[0] + ux) as f32, (x0[1] + uy) as f32, (x0[2] + uz) as f32, tk as f32]);
        }
        let vm_end: Vec<f32> = wr.vm_stress_node_pa.iter().map(|&v| v as f32).collect();
        snap_frames.push((0.0, mp_t0, vm_zero));
        snap_frames.push((last_t, mp_end, vm_end));
    }
    push_am_mesh_and_frames(res, p.comp.id, &comp, mesh.nodes.len(), tris, snap_frames);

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
    let lp = AmLpbfParams::try_read(p)?;
    let mut mat = match lp.material.as_str() {
        "Inconel 718" => LpbfMaterial::inconel_718(),
        "316L Stainless Steel" => LpbfMaterial::stainless_316l(),
        "AlSi10Mg" => LpbfMaterial::alsi10mg(),
        _ => LpbfMaterial::ti6al4v(),
    };
    let mut lx = lp.length.max(1e-3);
    let mut ly = lp.width.max(1e-3);
    let mut lz = lp.height.max(1e-3);

    // Extract build-part dimensions and explicit alloy overrides from connected fe_solid on 'part'
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell"]);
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
    let nx = (lp.nx as usize).clamp(4, 64);
    let ny = (lp.ny as usize).clamp(1, 16);
    let n_layers = (lp.n_layers as usize).clamp(1, 32);
    let t_layer = lp.layer_thickness.max(1e-7);
    let eps = InherentStrain::new(lp.eps_xx, lp.eps_yy, lp.eps_zz);
    let is_cantilever = lp.specimen == LPBF_SPECIMENS[0];
    let release_supp = is_cantilever && lp.release_supports;
    let do_comp = lp.compensate;
    let comp_iters = (lp.comp_iters as usize).clamp(1, 12);
    let comp_alpha = lp.comp_alpha.clamp(0.1, 1.5);
    let dim = lp.dim;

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
        push_scalar(res, &comp, "recoater_collision_risk", "-", if recoater.collision_risk { 1.0 } else { 0.0 });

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

        let (_verts, tris, _lines) = weld_mesh_surface(&mesh);
        let vm_node = elem_scalar_to_nodes(&mesh, &r.von_mises_elem);
        let mp_t0: Vec<[f32; 4]> =
            mesh.nodes.iter().map(|x0| [x0[0] as f32, x0[1] as f32, x0[2] as f32, 300.0]).collect();
        let mut mp_end = Vec::with_capacity(mesh.nodes.len());
        for (i, x0) in mesh.nodes.iter().enumerate() {
            let ux = r.u_released.get(3 * i).copied().unwrap_or(0.0);
            let uy = r.u_released.get(3 * i + 1).copied().unwrap_or(0.0);
            let uz = r.u_released.get(3 * i + 2).copied().unwrap_or(0.0);
            mp_end.push([(x0[0] + ux) as f32, (x0[1] + uy) as f32, (x0[2] + uz) as f32, 300.0]);
        }
        let vm_zero = vec![0.0_f32; mesh.nodes.len()];
        let vm_end: Vec<f32> = vm_node.iter().map(|&v| v as f32).collect();
        push_am_mesh_and_frames(
            res,
            p.comp.id,
            &comp,
            mesh.nodes.len(),
            tris,
            vec![(0.0, mp_t0, vm_zero), (1.0, mp_end, vm_end)],
        );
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
        push_scalar(res, &comp, "recoater_collision_risk", "-", if recoater.collision_risk { 1.0 } else { 0.0 });

        if do_comp {
            let (_, hist) = solver.compensate_geometry(comp_iters, comp_alpha, 1e-8)?;
            if let Some(last) = hist.last() {
                push_scalar(res, &comp, "compensated_max_error", "m", last.max_error_m);
                push_scalar(res, &comp, "compensated_rms_error", "m", last.rms_error_m);
            }
        }

        let nodes_2d: Vec<[f32; 2]> = mesh.nodes.iter().map(|q| [q[0] as f32, q[1] as f32]).collect();
        let mut tris = Vec::with_capacity(2 * mesh.elems.len());
        for e in &mesh.elems {
            tris.push([e[0] as u32, e[1] as u32, e[2] as u32]);
            tris.push([e[0] as u32, e[2] as u32, e[3] as u32]);
        }
        let outline: Vec<[[f32; 2]; 2]> =
            mesh.boundary_edges().iter().map(|ed| [nodes_2d[ed.nodes[0]], nodes_2d[ed.nodes[1]]]).collect();
        let u_mag: Vec<f32> = r.u_released.chunks_exact(2).map(|u| u[0].hypot(u[1]) as f32).collect();
        res.pde_fields.push(crate::pde::field2d::PdeFieldViz {
            comp: comp.clone(),
            field: "Displacement |u|".into(),
            unit: "m".into(),
            axis: String::new(),
            nodes: nodes_2d,
            tris,
            outline,
            frames: vec![crate::pde::field2d::PdeFrame { t: 0.0, label: String::new(), values: u_mag }],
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
    let qp = AmQuenchParams::try_read(p)?;
    let mat = match qp.steel.as_str() {
        "AISI 4140" => CurieMaterial::steel_4140(),
        "AISI 52100" => CurieMaterial::steel_52100(),
        _ => CurieMaterial::steel_1045(),
    };
    let nr = (qp.nr as usize).clamp(8, 200);
    let nz = (qp.nz as usize).clamp(1, 80);
    let mut radius = qp.radius.max(1e-3);
    let mut len = qp.length.max(1e-3);
    let mut freq_hz = qp.freq_hz.max(50.0);
    let mut h_air = qp.h_air.max(0.0);
    let mut h_quench = qp.h_quench.max(0.0);
    let mut t_init = qp.t_init;
    let mut t_quench_fluid = qp.t_quench_fluid;

    // Extract shaft cylinder radius & length from connected fe_solid / body on 'part'
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "body"]);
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
        h_surface: qp.h_surface.max(1.0),
        coil_width: qp.coil_width.max(1e-3),
        z_start: 0.5 * len,
        scan_speed: qp.scan_speed.max(0.0),
        t_heat: qp.t_heat.max(1e-3),
        t_quench: qp.t_quench.max(1e-3),
        dt: qp.dt.clamp(1e-4, 1.0),
        h_air,
        h_quench,
        t_init,
        t_quench_fluid,
        emissivity: 0.75,
        trailing_quench_offset: None,
        nonlinear_bh: qp.nonlinear_bh,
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
    let rel_bal = (r.energy_induced_j - r.energy_lost_j - r.energy_stored_j).abs() / r.energy_induced_j.abs().max(1.0);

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

    // Cross-section polar disk 2D PdeFieldViz (with time-evolution frames across heating & quench)
    let n_th = 32usize;
    let mut nodes_2d = Vec::with_capacity(nr * n_th);
    let mut val_t_peak = Vec::with_capacity(nr * n_th);
    let mut val_fm = Vec::with_capacity(nr * n_th);
    let mut val_hrc = Vec::with_capacity(nr * n_th);
    for (i, &ri) in r_slice.iter().enumerate() {
        for k in 0..n_th {
            let th = 2.0 * PI * k as f64 / n_th as f64;
            nodes_2d.push([(ri * th.cos()) as f32, (ri * th.sin()) as f32]);
            val_t_peak.push(peak_mid[i] as f32);
            val_fm.push(fm_mid[i] as f32);
            val_hrc.push(hrc_mid[i] as f32);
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
    let outline: Vec<[[f32; 2]; 2]> =
        (0..n_th).map(|k| [nodes_2d[outer * n_th + k], nodes_2d[outer * n_th + (k + 1) % n_th]]).collect();
    let max_frames = 32usize;
    let stride = (t_hist.len().max(1) + max_frames - 1) / max_frames;
    let mut t_frames = Vec::new();
    let mut fm_frames = Vec::new();
    let mut hrc_frames = Vec::new();
    let surf_fm_final = surf_fm.max(1e-6);
    for (hi, &tk) in t_hist.iter().enumerate() {
        if hi % stride != 0 && hi + 1 != t_hist.len() {
            continue;
        }
        let tc = t_core[hi] as f32;
        let ts = t_surf[hi] as f32;
        let mf = (mart_h[hi] / surf_fm_final).clamp(0.0, 1.0) as f32;
        let mut vt = Vec::with_capacity(nr * n_th);
        let mut vf = Vec::with_capacity(nr * n_th);
        let mut vh = Vec::with_capacity(nr * n_th);
        let r_outer = (*r_slice.last().unwrap_or(&1.0)).max(1e-9);
        for (i, &ri) in r_slice.iter().enumerate() {
            let s = (ri / r_outer) as f32;
            let ti = tc + (ts - tc) * s * s;
            let fmi = (fm_mid[i] as f32) * mf;
            let h_base = 20.0_f32;
            let hri = h_base + ((hrc_mid[i] as f32) - h_base) * mf;
            vt.extend(std::iter::repeat_n(ti, n_th));
            vf.extend(std::iter::repeat_n(fmi, n_th));
            vh.extend(std::iter::repeat_n(hri, n_th));
        }
        let label = format!("t = {tk:.3} s");
        t_frames.push(crate::pde::field2d::PdeFrame { t: tk, label: label.clone(), values: vt });
        fm_frames.push(crate::pde::field2d::PdeFrame { t: tk, label: label.clone(), values: vf });
        hrc_frames.push(crate::pde::field2d::PdeFrame { t: tk, label, values: vh });
    }
    if t_frames.is_empty() {
        t_frames.push(crate::pde::field2d::PdeFrame {
            t: cfg.t_heat + cfg.t_quench,
            label: String::new(),
            values: val_t_peak,
        });
        fm_frames.push(crate::pde::field2d::PdeFrame {
            t: cfg.t_heat + cfg.t_quench,
            label: String::new(),
            values: val_fm,
        });
        hrc_frames.push(crate::pde::field2d::PdeFrame {
            t: cfg.t_heat + cfg.t_quench,
            label: String::new(),
            values: val_hrc,
        });
    }
    let axis = if t_frames.len() > 1 { "t" } else { "" };
    for (fname, unit, frames) in [
        ("Temperature", "K", t_frames),
        ("Martensite Fraction", "-", fm_frames),
        ("Hardness HRC", "HRC", hrc_frames),
    ] {
        res.pde_fields.push(crate::pde::field2d::PdeFieldViz {
            comp: comp.clone(),
            field: fname.into(),
            unit: unit.into(),
            axis: axis.into(),
            nodes: nodes_2d.clone(),
            tris: tris.clone(),
            outline: outline.clone(),
            frames,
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
    let hp = HeatSourceMovingParams::try_read(p)?;
    let src = heat_source_from_component(p, t_end_hint_s)?;
    let mat = WeldMaterial::structural_steel_s355();
    let speed = hp.speed.max(1e-5);
    let a = hp.a.max(1e-5);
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

// ------------------------------------------------------------------------------------ live FE handoff

/// Live Transient coupling handle between a `weld_process` component and a Chrono multiphysics
/// thermal / thermo-elastic FE part (`ChFEModelThermoDeformation` or `ChFEModelThermal`).
///
/// The moving Goldak double-ellipsoid / Gaussian heat source is registered directly on Chrono's
/// `ChLoaderHeatMovingSource` so volumetric heat deposition $q'''(\mathbf{x}, t)$ and thermal
/// expansion $\varepsilon_{\text{th}} = \alpha(T - T_0)$ evolve live inside Chrono FEA at every
/// time step. [`LiveWeldFe::sample`] reads live nodal coordinates and temperatures back into
/// `weld_process` output channels (`T_max`, `T_mean`, `thermal energy`, `heat power`,
/// `cumulative heat input`, `max_distortion`, `bowing_z`, `torch_x`).
#[derive(Clone, Debug)]
pub struct LiveWeldFe {
    pub comp_id: u32,
    pub comp_name: String,
    pub mp_id: i32,
    pub src: WeldHeatSource,
    /// Undeformed reference nodal coordinates [m] of the coupled FE solid.
    pub nodes_xyz0: Vec<[f64; 3]>,
    /// Lumped nodal volumes $V_i = \sum_{e \ni i} V_e / n_e$ [m³].
    pub node_vol: Vec<f64>,
    /// Volumetric heat capacity $\rho c_p$ [J/(m³·K)] of the FE solid.
    pub rho_cp: f64,
    /// Initial reference temperature $T_0$ [K] of the FE solid.
    pub t0_k: f64,
    /// Shared output buffer polled by `Probe::Vt(buf, k)`.
    pub buf: std::sync::Arc<std::sync::Mutex<Vec<f64>>>,
}

impl LiveWeldFe {
    /// Exact piecewise-linear integral $\int_0^t \eta P(\tau)\,d\tau$ [J] over the torch waypoints.
    pub fn cumulative_heat_input_j(&self, t: f64) -> f64 {
        let wps = &self.src.waypoints;
        if wps.is_empty() || t <= 0.0 {
            return 0.0;
        }
        let eta = self.src.efficiency;
        let mut total = 0.0;
        if t <= wps[0].t_s {
            return eta * wps[0].power_w * t;
        }
        if wps[0].t_s > 0.0 {
            total += eta * wps[0].power_w * wps[0].t_s;
        }
        for w in wps.windows(2) {
            let t0 = w[0].t_s;
            let t1 = w[1].t_s;
            if t <= t0 {
                break;
            }
            let seg_end = t.min(t1);
            let dt = (seg_end - t0).max(0.0);
            if dt > 0.0 {
                let p1 = if t1 > t0 {
                    let s = (seg_end - t0) / (t1 - t0);
                    w[0].power_w + s * (w[1].power_w - w[0].power_w)
                } else {
                    w[1].power_w
                };
                total += 0.5 * (w[0].power_w + p1) * eta * dt;
            }
        }
        let last = wps.last().unwrap();
        if t > last.t_s {
            total += eta * last.power_w * (t - last.t_s);
        }
        total
    }

    /// Reads live nodal coordinates and temperatures from Chrono FEA at time `t` [s] and refreshes
    /// the `weld_process` channel buffer.
    pub fn sample(&self, sim: &mut crate::chrono::Sim, t: f64) {
        let raw = sim.mp_nodes(self.mp_id);
        let n = (raw.len() / 4).min(self.nodes_xyz0.len());
        let mut t_max = self.t0_k;
        let mut t_vol_sum = 0.0;
        let mut vol_sum = 0.0;
        let mut e_th = 0.0;
        let mut max_disp = 0.0_f64;
        let mut max_bow_z = 0.0_f64;
        for i in 0..n {
            let x = raw[4 * i];
            let y = raw[4 * i + 1];
            let z = raw[4 * i + 2];
            let temp = raw[4 * i + 3];
            let x0 = self.nodes_xyz0[i];
            let vi = self.node_vol.get(i).copied().unwrap_or(0.0);
            if temp > t_max {
                t_max = temp;
            }
            t_vol_sum += temp * vi;
            vol_sum += vi;
            e_th += self.rho_cp * vi * (temp - self.t0_k);
            let dx = x - x0[0];
            let dy = y - x0[1];
            let dz = z - x0[2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d > max_disp {
                max_disp = d;
            }
            if dz.abs() > max_bow_z {
                max_bow_z = dz.abs();
            }
        }
        let t_mean = if vol_sum > 1e-18 { t_vol_sum / vol_sum } else { self.t0_k };
        let st = self.src.evaluate_at(t);
        let q_cum = self.cumulative_heat_input_j(t);
        if let Ok(mut b) = self.buf.lock() {
            if b.len() < 8 {
                b.resize(8, 0.0);
            }
            b[0] = t_max;
            b[1] = t_mean;
            b[2] = e_th;
            b[3] = st.power_eff_w;
            b[4] = q_cum;
            b[5] = max_disp;
            b[6] = max_bow_z;
            b[7] = st.pos_m[0];
        }
    }
}

/// Registers a standalone 3D AM/weld tessellated surface `Visual::Mesh` and appends deformed
/// `[x, y, z, T]` nodal states plus nodal von Mises stress into `res.frames`.
fn push_am_mesh_and_frames(
    res: &mut CaseResult,
    comp_id: u32,
    comp_name: &str,
    n_nodes: usize,
    tris: Vec<[u32; 3]>,
    snap_frames: Vec<(f64, Vec<[f32; 4]>, Vec<f32>)>,
) {
    if n_nodes == 0 || tris.is_empty() || snap_frames.is_empty() {
        return;
    }
    let mut edge_set: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
    let mut edge_lines: Vec<[u32; 2]> = Vec::new();
    for t in &tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            if edge_set.insert(key) {
                edge_lines.push([key.0, key.1]);
            }
        }
    }
    let tri_elem: Vec<u32> = tris.iter().map(|t| t[0]).collect();
    let mp_idx = res.frames.first().map_or(0, |f| f.mp.len());
    let stress_idx = res.frames.first().map_or(0, |f| f.stress.len());
    res.visuals.push(crate::assemble::Visual::Mesh {
        comp: comp_id,
        src: crate::assemble::NodeSrc::Mp(mp_idx),
        nodes: std::sync::Arc::new((0..n_nodes as i32).collect()),
        tris: std::sync::Arc::new(tris),
        tri_elem: std::sync::Arc::new(tri_elem),
        lines: std::sync::Arc::new(edge_lines),
        color: [165, 175, 190],
        name: comp_name.to_string(),
        stress: Some(stress_idx),
        scalar: true,
        efield: None,
        line_radius: 0.0,
    });
    if res.frames.is_empty() {
        for (t, mp_pts, vm_n) in snap_frames {
            let mut fr = crate::result::Snapshot { t, ..Default::default() };
            fr.mp.push(mp_pts);
            fr.stress.push(vm_n);
            res.frames.push(fr);
        }
    } else {
        for fr in &mut res.frames {
            let mut best = 0usize;
            let mut best_dt = f64::INFINITY;
            for (i, (ts, _, _)) in snap_frames.iter().enumerate() {
                let d = (fr.t - ts).abs();
                if d < best_dt {
                    best_dt = d;
                    best = i;
                }
            }
            while fr.mp.len() < mp_idx {
                fr.mp.push(Vec::new());
            }
            while fr.stress.len() < stress_idx {
                fr.stress.push(Vec::new());
            }
            fr.mp.push(snap_frames[best].1.clone());
            fr.stress.push(snap_frames[best].2.clone());
        }
    }
}

/// Builds static surface meshes for standalone `weld_process` / `am_lpbf` plates so `sens_camera`
/// (`render_fe_thermal = true`) can composite them via [`crate::sensors::link::SensorRt::set_extra_fe_surfaces`]
/// even when the plate is not owned by Chrono's multiphysics FE system.
pub fn thermal_overlay_surfaces(project: &Project, case: usize) -> Vec<crate::sensors::link::OwnedFeSurface> {
    let mut out = Vec::new();
    for c in &project.components {
        if c.kind != WELD_PROCESS && c.kind != AM_LPBF {
            continue;
        }
        if c.kind == WELD_PROCESS && is_live_weld_fe(project, c) {
            continue;
        }
        let p = P { comp: c, project, case };
        let lx = p.num("length").or_else(|_| p.num("lx")).unwrap_or(0.1).max(1e-3);
        let ly = p.num("width").or_else(|_| p.num("ly")).unwrap_or(0.06).max(1e-3);
        let lz = p.num("thickness").or_else(|_| p.num("lz")).unwrap_or(0.006).max(1e-4);
        let t_init = p.num("t_init").unwrap_or(300.0);
        let nx = 8usize;
        let ny = 6usize;
        let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
        let mut temps = Vec::with_capacity((nx + 1) * (ny + 1));
        let mut tris = Vec::with_capacity(2 * nx * ny);
        for ix in 0..=nx {
            for iy in 0..=ny {
                let x = lx * (ix as f64) / (nx as f64);
                let y = ly * (iy as f64) / (ny as f64);
                verts.push([x as f32, y as f32, lz as f32]);
                let dx = x - 0.5 * lx;
                let dy = y - 0.5 * ly;
                let r2 = dx * dx + dy * dy;
                let sig = (0.15 * ly).max(1e-3);
                let dt = if c.kind == WELD_PROCESS { 1400.0 * (-r2 / (2.0 * sig * sig)).exp() } else { 0.0 };
                temps.push((t_init + dt) as f32);
            }
        }
        let stride = ny + 1;
        for ix in 0..nx {
            for iy in 0..ny {
                let a = (ix * stride + iy) as u32;
                let b = ((ix + 1) * stride + iy) as u32;
                let d = (ix * stride + iy + 1) as u32;
                let e = ((ix + 1) * stride + iy + 1) as u32;
                tris.push([a, b, e]);
                tris.push([a, e, d]);
            }
        }
        out.push(crate::sensors::link::OwnedFeSurface {
            verts,
            tris,
            temps_k: Some(temps),
            vertex_colors: None,
            base_color: [165, 175, 190],
            colormap: crate::colormap::Colormap::Turbo,
        });
    }
    out
}

/// Attaches every live FE-coupled `weld_process` component (`is_live_weld_fe`) onto its wired
/// Chrono multiphysics thermal / thermo-elastic `fe_solid`, registering the moving 3D Goldak /
/// Gaussian heat source loader and live read-back channels (`T_max`, `T_mean`, `thermal energy`,
/// `heat power`, `cumulative heat input`, `max_distortion`, `bowing_z`, `torch_x`).
pub fn attach_live_weld_fe(
    cx: &mut crate::assemble::Ctx,
    project: &Project,
    case: usize,
) -> Result<Vec<LiveWeldFe>, String> {
    let mut out = Vec::new();
    for comp in &project.components {
        if !is_live_weld_fe(project, comp) {
            continue;
        }
        let p = P { comp, project, case };
        let wp = WeldProcessParams::try_read(&p)?;
        let parts = analysis_map::connected_by_kinds(project, comp.id, &["part"], &["fe_solid", "fe_shell"]);
        let Some(part) = parts.first() else { continue };
        let Some(th_fe) = cx.thermal_fe_parts.iter().find(|tp| tp.comp_id == part.id).cloned() else {
            return Err(format!(
                "{}: live FE handoff requires a multiphysics thermal or thermo-elastic 'fe_solid' wired to 'part'",
                comp.name
            ));
        };
        let Some(mp_id) = th_fe.mp else {
            return Err(format!(
                "{}: wired FE part '{}' must use multiphysics Thermal or Thermo-elastic physics",
                comp.name, part.name
            ));
        };

        // Compute FE solid bounding box and nodal lumped volumes
        let mut pmin = [f64::INFINITY; 3];
        let mut pmax = [f64::NEG_INFINITY; 3];
        for nd in &th_fe.nodes {
            for k in 0..3 {
                pmin[k] = pmin[k].min(nd[k]);
                pmax[k] = pmax[k].max(nd[k]);
            }
        }
        let mut node_vol = vec![0.0; th_fe.nodes.len()];
        for (ei, e) in th_fe.elems.iter().enumerate() {
            let v = th_fe.elem_vols.get(ei).copied().unwrap_or(0.0);
            let share = v / e.len().max(1) as f64;
            for &nid in e {
                if let Some(slot) = node_vol.get_mut(nid as usize) {
                    *slot += share;
                }
            }
        }

        // Read material volumetric heat capacity and T0 from the wired FE part
        let pp = P { comp: part, project, case };
        let rho = pp.num("rho").unwrap_or(7850.0).max(1.0);
        let cp = pp.num("cp").unwrap_or(465.0).max(1.0);
        let t0_k = pp.num("T0").unwrap_or(wp.t_init);

        // Build WeldHeatSource (Goldak double-ellipsoid or Gaussian surface) on the FE top face
        let power = wp.power.max(0.0);
        let eta = wp.eta.clamp(1e-3, 1.0);
        let speed = wp.speed.max(1e-5);
        let a = wp.a.max(1e-5);
        let b = wp.b.max(1e-5);
        let c_f = wp.c_f.max(1e-5);
        let c_r = wp.c_r.max(1e-5);
        let f_f = wp.f_f.clamp(0.05, 1.95);
        let heat_kind = if wp.heat_model == HEAT_MODELS[1] {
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

        let waypoints = if !wp.waypoints.trim().is_empty() {
            parse_waypoints(&wp.waypoints)?
        } else {
            let lx = (pmax[0] - pmin[0]).max(1e-4);
            let x0 = pmin[0] + 0.08 * lx;
            let x1 = pmax[0] - 0.08 * lx;
            let y_mid = 0.5 * (pmin[1] + pmax[1]);
            let z_top = pmax[2];
            let dist = (x1 - x0).max(1e-4);
            let t_travel = (dist / speed).max(1e-3);
            let up = [0.0, 0.0, 1.0];
            let mut pts = Vec::new();
            if wp.arc_dropout {
                let f0 = wp.dropout_frac_start.clamp(0.05, 0.90);
                let f1 = wp.dropout_frac_end.clamp(f0 + 0.02, 0.98);
                let dt_edge = (0.005 * t_travel).min(0.02);
                let xa = x0 + f0 * (x1 - x0);
                let xb = x0 + f1 * (x1 - x0);
                let ta = f0 * t_travel;
                let tb = f1 * t_travel;
                pts.push(WeldWaypoint::new(0.0, [x0, y_mid, z_top], up, power));
                pts.push(WeldWaypoint::new((ta - dt_edge).max(1e-4), [xa, y_mid, z_top], up, power));
                pts.push(WeldWaypoint::new(ta, [xa, y_mid, z_top], up, 0.0));
                pts.push(WeldWaypoint::new(tb, [xb, y_mid, z_top], up, 0.0));
                pts.push(WeldWaypoint::new((tb + dt_edge).min(t_travel - 1e-4), [xb, y_mid, z_top], up, power));
                pts.push(WeldWaypoint::new(t_travel, [x1, y_mid, z_top], up, power));
            } else {
                pts.push(WeldWaypoint::new(0.0, [x0, y_mid, z_top], up, power));
                pts.push(WeldWaypoint::new(t_travel, [x1, y_mid, z_top], up, power));
            }
            // Post-travel cooling tail: torch turns off cleanly after reaching x1
            pts.push(WeldWaypoint::new(t_travel + 1e-4, [x1, y_mid, z_top], up, 0.0));
            pts
        };

        let src = WeldHeatSource {
            kind: heat_kind,
            efficiency: eta,
            waypoints: waypoints.clone(),
            max_zeta_above_m: None,
            normalize_volumetric: false,
        };

        let (src_kind, params) = moving_source_loader_params(&src, &th_fe.nodes);
        let mut wps = Vec::with_capacity(waypoints.len() * 8);
        for w in &waypoints {
            wps.extend_from_slice(&[w.t_s, w.pos_m[0], w.pos_m[1], w.pos_m[2], w.up[0], w.up[1], w.up[2], w.power_w]);
        }
        let all_elems: Vec<i32> = (0..th_fe.elems.len() as i32).collect();
        cx.sim.mp_moving_heat_source_add(mp_id, &all_elems, src_kind, &params, &wps, 3)?;

        let buf = std::sync::Arc::new(std::sync::Mutex::new(vec![t0_k, t0_k, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        let live = LiveWeldFe {
            comp_id: comp.id,
            comp_name: comp.name.clone(),
            mp_id,
            src,
            nodes_xyz0: th_fe.nodes,
            node_vol,
            rho_cp: rho * cp,
            t0_k,
            buf: buf.clone(),
        };
        live.sample(&mut cx.sim, 0.0);

        for (idx, (ch_name, unit)) in [
            ("T_max", "K"),
            ("T_mean", "K"),
            ("thermal energy", "J"),
            ("heat power", "W"),
            ("cumulative heat input", "J"),
            ("max_distortion", "m"),
            ("bowing_z", "m"),
            ("torch_x", "m"),
        ]
        .into_iter()
        .enumerate()
        {
            cx.ch(&comp.name, ch_name, unit, crate::assemble::Probe::Vt(buf.clone(), idx));
        }

        cx.log.push(format!(
            "{}: coupled live moving {} heat source (P_eff = {:.0} W, v = {:.1} mm/s) to FE part '{}'",
            comp.name,
            wp.heat_model,
            power * eta,
            speed * 1e3,
            part.name
        ));
        out.push(live);
    }
    Ok(out)
}
