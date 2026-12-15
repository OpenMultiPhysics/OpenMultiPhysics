//! `fvm_flow_2d`: incompressible 2D flow (steady SIMPLEC / transient PISO, laminar or k-ω SST,
//! optional energy equation with Boussinesq buoyancy and discrete-ordinates radiation) on a built-in channel, lid-driven cavity or
//! backward-facing step, or on a bound 2D geometry asset with per-side boundary conditions.
//!
//! The component runs on its own (no connections, no Chrono system): Static study = steady
//! solution, Transient study = time-accurate PISO with the study step. Results:
//! * channels: probe values, extreme speed, patch flows, pressure drop, wall shear force, wall heat
//!   flow, radiative wall heat flow and radiation power balance, mass imbalance (Transient: one sample per output time; Static: one sample);
//! * metrics: the same at the end plus case-specific checks (fully developed pressure gradient,
//!   friction velocity and Re_τ of periodic channels, reattachment length behind the step,
//!   deviation from Ghia et al. (1982) for the cavity at Re = 100, Nusselt number);
//! * curves: residual history, velocity profiles, wall shear stress and Nusselt number along the
//!   bottom wall;
//! * fields (Fields view): speed, velocity components, pressure, k, ω, ν_t, T, incident radiation and
//!   radiative source at the mesh
//!   vertices (Transient: one per stored output time, listed on the "frequency" axis as times in s).

use super::cases::{self, Profile};
use super::direct::{AmgCg, DirectLu};
use super::linalg::{LinearSolver, Pcg};
use super::mesh::{dot, norm, sub, triangles_2d, Mesh, V3};
use super::ops::{self, ConvScheme, TimeScheme};
use super::radiation_do::{Quadrature, Spectral};
use super::solver::{Algorithm, Boussinesq, FlowSolver, Init, PatchBc, Residuals, Settings, Thermal, Turbulence, WallTreatment, AUTO_DIRECT_MAX_CELLS_2D};
use super::turb::{GekoCoeffs, Hybrid, Sgs, Transition, TurbOptions};
use crate::assemble::P;
use crate::library::{boolean, choice, int, interface, num, vec3, Cat, CompDef, Dim, Domain, ParamDef, Side};
use crate::model::{Component, Project, StudyKind};
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain};
use crate::validate::{Issue, analysis_map};
use crate::wbm_link::FieldResult;
use std::sync::atomic::{AtomicBool, Ordering};

pub const KIND: &str = "fvm_flow_2d";
/// Largest number of cells of one component (run time and memory bound).
const MAX_CELLS: usize = 200_000;
/// Largest number of stored field frames of a transient run.
const MAX_FIELD_FRAMES: usize = 40;

pub const SHAPES: &[&str] = &["Channel", "Lid-driven cavity", "Backward-facing step", "Geometry", "Flat plate"];
pub const TURB: &[&str] = &["Laminar", "k-ω SST", "GEKO (generalised k-ω)", "Reynolds stress (SSG/LRR-ω)"];
pub const HYBRID: &[&str] = &["RANS", "DDES shielding"];
pub const SGS: &[&str] = &["WALE", "Smagorinsky"];
pub const WALL_TREAT: &[&str] = &["Automatic (wall functions)", "Low-Re (resolve to y⁺ ≈ 1)"];
pub const ALGORITHMS: &[&str] = &["SIMPLEC", "SIMPLE"];
pub const SCHEMES: &[&str] = &["Linear upwind (2nd order)", "Bounded central (Gamma)", "Central (2nd order)", "Upwind (1st order)"];
pub const P_SOLVERS: &[&str] = &["Auto", "DIC-PCG", "CG + AMG", "Direct (sparse LU)"];
pub const TIME_SCHEMES: &[&str] = &["Euler (1st order)", "BDF2 (2nd order)"];
pub const PROFILES: &[&str] = &["Uniform", "Parabolic (laminar, fully developed)", "Power law 1/7 (turbulent)"];
pub const WALL_THERMAL: &[&str] = &["Adiabatic", "Fixed temperature", "Heat flux"];
pub const HEAT_SPEC: &[&str] = &["Flux density (W/m²)", "Total power (W)"];
pub const RADIATION: &[&str] = &["None", "Discrete ordinates (gray)"];
pub const RAD_QUAD: &[&str] = &["S4", "S6", "S8"];
pub const SIDE_BC: &[&str] = &["Wall", "Velocity inlet", "Pressure outlet", "Symmetry", "Moving wall"];

const CHANNEL: &[&str] = &["Channel"];
const STEP: &[&str] = &["Backward-facing step"];
const GEOM: &[&str] = &["Geometry"];
const CH_CAV: &[&str] = &["Channel", "Lid-driven cavity"];
const PLATE: &[&str] = &["Flat plate"];
const CH_CAV_PLATE: &[&str] = &["Channel", "Lid-driven cavity", "Flat plate"];
const STEP_PLATE: &[&str] = &["Backward-facing step", "Flat plate"];
const WITH_INLET: &[&str] = &["Channel", "Backward-facing step", "Geometry", "Flat plate"];
const WITH_MOVING: &[&str] = &["Lid-driven cavity", "Geometry"];
const TURBULENT: &[&str] = &["k-ω SST", "GEKO (generalised k-ω)", "Reynolds stress (SSG/LRR-ω)"];
const TWO_EQ: &[&str] = &["k-ω SST", "GEKO (generalised k-ω)"];
const GEKO: &[&str] = &["GEKO (generalised k-ω)"];
const DDES: &[&str] = &["DDES shielding"];
const TRUE: &[&str] = &["true"];
const TRANSIENT: &[&str] = &["Transient"];
const RAD_ON: &[&str] = &["Discrete ordinates (gray)"];

/// Sides of a bound geometry: (name, attribute, label, default).
const SIDES: [(&str, &str, &str, &str); 5] = [
    ("left", "bc_left", "Left side (x min)", "Velocity inlet"),
    ("right", "bc_right", "Right side (x max)", "Pressure outlet"),
    ("bottom", "bc_bottom", "Bottom side (y min)", "Wall"),
    ("top", "bc_top", "Top side (y max)", "Wall"),
    ("other", "bc_other", "Other edges (holes, curves)", "Wall"),
];

/// Per-side wall emissivity of a bound geometry: (side, attribute, label). Values ≤ 0 fall back to `rad_eps`.
const RAD_EPS_SIDES: [(&str, &str, &str); 5] = [
    ("left", "rad_eps_left", "Emissivity, left side"),
    ("right", "rad_eps_right", "Emissivity, right side"),
    ("bottom", "rad_eps_bottom", "Emissivity, bottom side"),
    ("top", "rad_eps_top", "Emissivity, top side"),
    ("other", "rad_eps_other", "Emissivity, other edges"),
];

pub fn is_fvm(kind: &str) -> bool {
    kind == KIND
}

pub fn has_fvm(p: &Project) -> bool {
    p.components.iter().any(|c| is_fvm(&c.kind))
}

/// Whether the model is driven exclusively by `fvm_flow_2d` components (standalone or wired to
/// `cfd_domain` / `cfd_*` flow items and thermal boundaries on the model map).
pub fn fvm_only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, is_fvm)
}

/// Library definition.
pub fn defs() -> Vec<CompDef> {
    let g_dom = "Domain";
    let g_fl = "Fluid";
    let g_mod = "Model";
    let g_bc = "Boundary conditions";
    let g_sol = "Solver";
    let g_out = "Output";
    let mut params: Vec<ParamDef> = vec![
        choice("shape", "Geometry", g_dom, SHAPES, "Channel").help(
            "Channel [0, L] × [0, H]: inlet at x = 0, outlet at x = L, walls at y = 0 and H (or periodic in x, or symmetry at y = 0). \
             Lid-driven cavity [0, L] × [0, H]: the top wall moves with the wall velocity. Backward-facing step: step of height h at x = 0 \
             on the bottom wall, inlet at x = −L_up, outlet at x = L_down. Geometry: the bound 2D geometry asset meshed with triangles, \
             with a boundary condition per side of its bounding box. Flat plate: zero-pressure-gradient plate of length L on y = 0 from the \
             leading edge x = 0, inlet at x = −L_up, slip planes upstream of the plate and at y = H, outlet at x = L; cells cluster at the \
             wall and the leading edge (skin friction versus Re_x against Blasius and Schlichting).",
        ),
        num("length", "Length L", g_dom, "m", 2.0).when("shape", CH_CAV_PLATE).help("Flat plate: plate length (leading edge to outlet)."),
        num("height", "Height H", g_dom, "m", 0.1).when("shape", CH_CAV_PLATE).help(
            "Full channel height (half channel: the half height, symmetry plane at y = 0). Flat plate: height of the domain above the plate \
             (several boundary-layer thicknesses).",
        ),
        boolean("periodic", "Periodic in x (fully developed)", g_dom, false).when("shape", CHANNEL).help("Streamwise periodic channel driven by the pressure gradient below (no inlet / outlet)."),
        num("dpdx", "Driving pressure gradient −dp/dx", g_dom, "Pa/m", 1.0).when("shape", CHANNEL).when("periodic", TRUE).help("Streamwise driving pressure drop per unit length −dp/dx applied as a uniform body force (−dp/dx)/ρ in a periodic channel [Pa/m]."),
        boolean("half", "Half channel (symmetry at y = 0)", g_dom, false).when("shape", CHANNEL).help("Models only the upper half of a symmetric channel with a slip symmetry plane at y = 0 and a wall at y = H."),
        int("nx", "Cells along x", g_dom, 100).when("shape", CH_CAV_PLATE).help("Flat plate: cells along the plate (about 1/12 of them are added upstream)."),
        int("ny", "Cells along y", g_dom, 20).when("shape", CH_CAV_PLATE).help("Number of finite-volume cells across the channel, cavity, or boundary-layer height (y direction)."),
        num("y1", "First cell height at the plate", g_dom, "m", 5e-5).when("shape", PLATE).help(
            "Cells grow geometrically from the plate. Low-Re wall treatment and the γ transition model need a first-cell y⁺ ≲ 1 (reported as a metric).",
        ),
        num("grading", "Cell size ratio centre / wall", g_dom, "-", 1.0).when("shape", CH_CAV).help("1: uniform; > 1 clusters the cells at the walls (turbulent channels: choose it for the first-cell y⁺ wanted)."),
        num("step_h", "Step height h", g_dom, "m", 0.0127).when("shape", STEP).help("Height h of the backward-facing step drop on the bottom wall at x = 0 [m]."),
        num("chan_h", "Channel height downstream", g_dom, "m", 0.1143).when("shape", STEP).help("Height behind the step (the inlet channel is this minus h)."),
        num("l_up", "Inlet length upstream", g_dom, "m", 0.0508).when("shape", STEP_PLATE).help("Domain length upstream of the step (x = 0) or the flat-plate leading edge [m]."),
        num("l_down", "Outlet length downstream", g_dom, "m", 0.381).when("shape", STEP).help("Channel length downstream of the step from x = 0 to the outlet [m]."),
        int("n_step", "Cells across the step", g_dom, 15).when("shape", STEP).help("Mesh density: the other directions scale with it (15: about 3 200 cells, 30: about 12 700)."),
        num("mesh_h", "Mesh size", g_dom, "m", 0.01).when("shape", GEOM).help("Target triangle edge length of the geometry mesh."),
        num("depth", "Out-of-plane depth", g_dom, "m", 1.0).help("Thickness in z: flows, forces and heat flows are per depth × depth."),
        num("rho", "Density ρ", g_fl, "kg/m³", 1.2),
        num("mu", "Dynamic viscosity μ", g_fl, "Pa·s", 1.8e-5).help("Fluid dynamic viscosity μ [Pa·s]. Sets kinematic viscosity ν = μ/ρ and the flow Reynolds number."),
        num("cp", "Specific heat c_p", g_fl, "J/(kg·K)", 1006.0).when("energy", TRUE).help("Constant-pressure specific heat capacity of the fluid for the energy equation [J/(kg·K)]."),
        num("k_th", "Thermal conductivity k", g_fl, "W/(m·K)", 0.026).when("energy", TRUE).help("Fluid molecular thermal conductivity k for heat diffusion in the energy equation [W/(m·K)]."),
        num("beta", "Thermal expansion coefficient β", g_fl, "1/K", 3.4e-3).when("energy", TRUE).when("boussinesq", TRUE).help("Volumetric thermal expansion coefficient β in the Boussinesq buoyancy source −β(T − T_ref)g [1/K] (≈ 1/T_ref for an ideal gas)."),
        choice("turbulence", "Turbulence model", g_mod, TURB, "Laminar").help(
            "Laminar; Menter's k-ω SST (2003); GEKO, the generalised k-ω model with tunable coefficients (defaults close to SST); \
             or the SSG/LRR-ω Reynolds-stress model (six stress equations: anisotropy, curvature and secondary flows).",
        ),
        num("geko_csep", "GEKO C_SEP (separation)", g_mod, "-", 1.75).when("turbulence", GEKO).help("0.7 … 2.5: larger values separate earlier in adverse pressure gradients."),
        num("geko_cnw", "GEKO C_NW (near wall)", g_mod, "-", 0.5).when("turbulence", GEKO).help("−2.0 … 2.0: larger values raise wall shear and heat transfer in non-equilibrium flows."),
        num("geko_cmix", "GEKO C_MIX (mixing layers)", g_mod, "-", 0.3).when("turbulence", GEKO).help(
            "0.0 … 1.0: spreading of free shear layers. Default 0.3 matches the coupled correlation \
             C_MIX,cor(C_SEP) = 0.35·sign(C_SEP − 1)·√|C_SEP − 1| ≈ 0.30 at C_SEP = 1.75; raise C_MIX together with C_SEP \
             to maintain mixing-layer spreading.",
        ),
        num("geko_cjet", "GEKO C_JET (jets)", g_mod, "-", 0.9).when("turbulence", GEKO).help(
            "0.0 … 1.0: jet sub-model of the free-shear-layer term: larger values reduce the spreading rate of jets while keeping \
             that of mixing layers.",
        ),
        num("geko_ccorner", "GEKO C_CORNER (corner flow / QCR)", g_mod, "-", 1.0).when("turbulence", GEKO).help(
            "0.0 … 1.5: scales Spalart (2000) QCR2000 quadratic Reynolds stress C_cr1 = 0.3·C_CORNER for normal-stress \
             anisotropy and corner secondary flows (0 disables QCR; 1 is standard QCR2000).",
        ),
        num("geko_ccurv", "GEKO C_CURV (curvature / rotation)", g_mod, "-", 1.0).when("turbulence", GEKO).help(
            "0.0 … 1.5: scales Smirnov & Menter (2009) Spalart–Shur streamline curvature / rotation factor on k and ω \
             production (0 disables curvature correction; 1 is standard SST-RC sensitivity).",
        ),
        boolean("transition", "Laminar-turbulent transition (γ model)", g_mod, false).when("turbulence", TWO_EQ).help(
            "Menter's one-equation intermittency model (2015): onset from the local free-stream turbulence and pressure gradient. \
             Needs a wall-resolving mesh (first-cell y⁺ ≲ 1, Low-Re wall treatment) and a realistic inlet turbulence intensity and length scale.",
        ),
        choice("hybrid", "Scale resolution", g_mod, HYBRID, "RANS").when("turbulence", TWO_EQ).when("@study", TRANSIENT).help(
            "DDES shielding: RANS in the shielded boundary layers, LES with the subgrid model below elsewhere (ν_t = f_s ν_RANS + (1 − f_s) ν_LES). \
             Needs a fine mesh, a time step with a Courant number below about 1 and central convection; a 2D model only resolves 2D eddies.",
        ),
        choice("sgs", "LES subgrid model", g_mod, SGS, "WALE").when("turbulence", TWO_EQ).when("@study", TRANSIENT).when("hybrid", DDES).help("Subgrid-scale eddy viscosity used in the LES region outside DDES-shielded boundary layers: WALE (vanishes automatically at walls) or standard Smagorinsky."),
        choice("wall_treat", "Wall treatment", g_mod, WALL_TREAT, "Automatic (wall functions)").when("turbulence", TURBULENT).help(
            "Automatic: blends the viscous-sublayer and log-law ω, wall viscosity from Reichardt's law of the wall and log-law production weighted in smoothly above y⁺ ≈ 11, valid for any first-cell y⁺. \
             Low-Re: integrates to the wall (first-cell y⁺ ≲ 1).",
        ),
        boolean("energy", "Energy equation (temperature)", g_mod, false).help("Solves the scalar temperature transport equation with convection, molecular/turbulent thermal diffusion, and optional buoyancy or radiation."),
        boolean("boussinesq", "Buoyancy (Boussinesq)", g_mod, false).when("energy", TRUE).help("Momentum source −β (T − T_ref) g."),
        num("t_ref", "Reference temperature", g_mod, "K", 293.15).when("energy", TRUE).when("boussinesq", TRUE).help("Reference temperature T_ref at which the Boussinesq buoyancy force −β(T − T_ref)g is zero [K]."),
        vec3("gravity", "Gravity (model plane)", g_mod, "m/s²", [0.0, -9.81, 0.0]).when("energy", TRUE).when("boussinesq", TRUE).help("Gravity in the x-y plane of the 2D model (independent of the study gravity, which points along −z for 3D models)."),
        choice("radiation", "Radiation", g_mod, RADIATION, "None").when("energy", TRUE).help(
            "Discrete ordinates: radiative transfer through a gray absorbing, emitting and isotropically scattering medium, coupled to the energy \
             equation by the source −∇·q_r (temperatures are absolute, in K). Fixed-temperature walls are diffuse gray at the wall temperature; \
             adiabatic and heat-flux walls re-radiate what they absorb (zero net radiative flux, the thermal condition stays the total wall heat \
             flux); inlets and outlets are openings to black surroundings at the inlet / outlet temperature; symmetry planes reflect.",
        ),
        choice("rad_quad", "Angular quadrature", g_mod, RAD_QUAD, "S6").when("energy", TRUE).when("radiation", RAD_ON).help(
            "Level-symmetric S_N: 12 (S4), 24 (S6) or 40 (S8) directions in 2D. Higher orders reduce the ray effect of small hot surfaces and narrow openings.",
        ),
        num("rad_kappa", "Absorption coefficient κ", g_mod, "1/m", 1.0).when("energy", TRUE).when("radiation", RAD_ON).help(
            "Gray absorption coefficient of the medium: about 0 for dry air, 0.1 … 1 for combustion gases (path length and composition), more for sooty flames.",
        ),
        num("rad_sigma_s", "Scattering coefficient σ_s", g_mod, "1/m", 0.0).when("energy", TRUE).when("radiation", RAD_ON).help("Isotropic scattering by particles or droplets."),
        int("rad_interval", "Radiation update interval", g_mod, 10).when("energy", TRUE).when("radiation", RAD_ON).help(
            "Static study: flow iterations per radiation solve. Transient study: time steps per radiation solve (1 unless the temperature changes slowly).",
        ),
        num("u_in", "Inlet mean velocity", g_bc, "m/s", 1.0).when("shape", WITH_INLET).help("Inlet bulk (or free-stream for power-law) speed normal to the inlet patch [m/s]."),
        choice("profile", "Inlet profile", g_bc, PROFILES, "Uniform").when("shape", WITH_INLET).help("Profile across the inlet with the given mean (power law: maximum) velocity."),
        num("delta_in", "Inlet boundary-layer thickness", g_bc, "m", 0.019).when("shape", WITH_INLET).when("profile", &["Power law 1/7 (turbulent)"]).help("Thickness δ of the incoming 1/7-power-law turbulent boundary layer on the walls of the inlet patch [m]."),
        num("tu", "Inlet turbulence intensity", g_bc, "-", 0.02).when("turbulence", TURBULENT).help("k = 1.5 (I U)²."),
        num("l_turb", "Inlet turbulence length scale", g_bc, "m", 0.001).when("turbulence", TURBULENT).help("ω = √k / (C_μ^¼ ℓ)."),
        num("p_out", "Outlet static pressure", g_bc, "Pa", 0.0).when("shape", WITH_INLET).help("Fixed gauge static pressure prescribed at pressure-outlet patches [Pa]."),
        vec3("u_wall", "Moving wall velocity", g_bc, "m/s", [1.0, 0.0, 0.0]).when("shape", WITH_MOVING).help("Velocity of the cavity lid / of the 'Moving wall' sides (tangential part used)."),
        num("t_in", "Inlet / initial temperature", g_bc, "K", 293.15).when("energy", TRUE).help("Temperature of fluid entering inlet patches and initial uniform domain temperature [K]."),
        choice("wall_thermal", "Wall thermal condition", g_bc, WALL_THERMAL, "Adiabatic").when("energy", TRUE).help("Thermal boundary condition applied on solid walls: Adiabatic (zero heat flux), Fixed temperature, or prescribed Heat flux into the fluid."),
        num("t_wall", "Wall temperature", g_bc, "K", 323.15).when("energy", TRUE).when("wall_thermal", &["Fixed temperature"]).help("Prescribed isothermal wall temperature [K] (used when no thermal boundary is wired to 'thermal'; a wired Fixed Temperature / Convection boundary always takes precedence)."),
        choice("q_wall_mode", "Wall heat input", g_bc, HEAT_SPEC, "Flux density (W/m²)").when("energy", TRUE).when("wall_thermal", &["Heat flux"]).help("Whether 'q_wall' (and a wired Heat Flow Source `th_heat_source`) specifies uniform wall heat flux density q'' [W/m²] or total wall power P [W] divided uniformly across the total wall area A_wall [m²]. A wired `heat_flux_bc` is always read as flux density [W/m²]."),
        num("q_wall", "Wall heat flux / power into the fluid", g_bc, "W/m² or W", 100.0).when("energy", TRUE).when("wall_thermal", &["Heat flux"]).help("Prescribed wall heat flux density [W/m²] or total wall power [W] entering the fluid according to 'Wall heat input' (positive heats the fluid; a wired thermal boundary on 'thermal' always takes precedence)."),
        num("rad_eps", "Wall emissivity ε", g_bc, "-", 0.8).when("energy", TRUE).when("radiation", RAD_ON).help(
            "Emissivity of fixed-temperature walls, in (0, 1] (Geometry: of every side without its own emissivity below). Adiabatic and heat-flux \
             walls re-radiate everything they absorb, whatever their emissivity.",
        ),
    ];
    for (_, key, label, def) in SIDES {
        params.push(choice(key, label, g_bc, SIDE_BC, def).when("shape", GEOM).help(
            "Boundary condition assigned to this bounding-box side (or interior/curved edges) of the bound 2D geometry: Wall (no-slip), Velocity inlet, Pressure outlet, Symmetry (zero normal velocity and shear), or Moving wall.",
        ));
    }
    for (_, key, label) in RAD_EPS_SIDES {
        params.push(num(key, label, g_bc, "-", -1.0).when("shape", GEOM).when("energy", TRUE).when("radiation", RAD_ON).help(
            "Emissivity of this side where it is a fixed-temperature wall, in (0, 1]. 0 or negative: the wall emissivity ε above.",
        ));
    }
    params.extend(super::shape_adjoint::params("Shape (adjoint)"));
    params.extend(super::cavitation::flow2d_params("Cavitation"));
    for p in &mut params {
        if p.help.is_empty() {
            match p.key {
                "bump_x0" => p.help = "Streamwise x coordinate of the cos² bottom-wall bump peak [m]. The interval [x₀ − w, x₀ + w] must stay inside the channel.",
                "rho_vap" => p.help = "Saturated vapour density ρ_v used by the homogeneous cavitation mass-transfer model [kg/m³] (water at 20 °C: 0.0173 kg/m³).",
                "cav_rb" => p.help = "Nucleus radius r_nuc (Schnerr-Sauer) or bubble radius R_B (Zwart-Gerber-Belamri) used to initiate cavitation growth [m] (default 1 μm).",
                _ => {}
            }
        }
    }
    params.extend([
        choice("algorithm", "Pressure-velocity coupling (steady)", g_sol, ALGORITHMS, "SIMPLEC").help("Static study. The Transient study uses PISO."),
        choice("scheme", "Convection scheme", g_sol, SCHEMES, "Linear upwind (2nd order)").help("Momentum and temperature; k and ω use upwind."),
        num("alpha_u", "Velocity under-relaxation", g_sol, "-", 0.7).help("Static study. 0.7 is robust on any mesh; 0.9 converges about three times faster on quadrilaterals."),
        num("alpha_p", "Pressure under-relaxation (SIMPLE)", g_sol, "-", 0.3).when("algorithm", &["SIMPLE"]).help("Under-relaxation factor for the pressure correction in steady SIMPLE, in [0.01, 1] [-]. Lower values stabilize difficult flows at the cost of slower convergence."),
        int("max_iter", "Maximum iterations (steady)", g_sol, 3000).help("Upper limit on steady SIMPLE/SIMPLEC outer iterations if the residual tolerance is not reached earlier."),
        num("tol", "Residual tolerance (steady)", g_sol, "-", 1e-6).help("Iterations stop when all normalised residuals are below it."),
        int("n_nonorth", "Non-orthogonal correctors", g_sol, 0).help("Extra pressure corrections on skewed meshes (one is added automatically above 5° non-orthogonality)."),
        choice("p_solver", "Pressure solver", g_sol, P_SOLVERS, "Auto").help("Auto: direct sparse Cholesky/LU up to 15,000 cells, CG + AMG above. DIC-PCG: iterative baseline. CG + AMG: large meshes. Direct: exact, for small/medium meshes."),
        choice("time_scheme", "Time scheme", g_sol, TIME_SCHEMES, "BDF2 (2nd order)").when("@study", TRANSIENT).help("Implicit time-integration scheme for transient PISO: 2nd-order BDF2 (recommended for time accuracy) or 1st-order backward Euler (more dissipative)."),
        int("n_corr", "PISO correctors (minimum)", g_sol, 2).when("@study", TRANSIENT).help("More are added (up to 20) until the continuity error is below 1e-6."),
        boolean("init_rest", "Start from rest", g_sol, false).help("Initial velocity zero (else the inlet velocity everywhere)."),
        vec3("probe", "Probe point", g_out, "m", [1.0, 0.05, 0.0]).help("Point whose velocity, pressure (and temperature) are recorded (x, y)."),
        num("profile_x", "Profile station x", g_out, "m", 1.0).help("x of the velocity profile curve u(y)."),
        boolean("store_fields", "Store fields", g_out, true).help("Velocity, pressure, turbulence and temperature fields for the Fields view."),
    ]);
    vec![CompDef {
        kind: KIND,
        name: "Flow 2D (finite volume, incompressible)",
        dim: Dim::D2,
        cat: Cat::Cfd,
        also: &[],
        icon: "FV",
        chrono: "native finite-volume solver (SIMPLEC / PISO, Rhie-Chow, k-ω SST / GEKO / SSG-LRR-ω, γ transition, DDES-shielded hybrid RANS-LES)",
        description: "Incompressible Navier-Stokes on a 2D unstructured finite-volume mesh: steady (Static study, SIMPLEC / SIMPLE) or time-accurate \
                      (Transient study, PISO), laminar or turbulent (k-ω SST, GEKO, SSG/LRR-ω Reynolds stresses; optional γ transition and DDES-shielded hybrid RANS-LES) \
                      with automatic wall treatment, optional energy equation with Boussinesq buoyancy and discrete-ordinates radiation. \
                      Built-in channel, lid-driven cavity, backward-facing step and flat plate, or a bound 2D geometry with a boundary condition per side. \
                      Wire 'fluid' to a CFD Fluid Domain (`cfd_domain` with inlets/bodies) and 'thermal' to thermal boundary conditions on the model map (also runs standalone).",
        interfaces: vec![
            interface("fluid", Domain::Fluid, false, Side::Left),
            interface("thermal", Domain::Heat, false, Side::Bottom),
        ],
        params,
    }]
}

/// Model-reference notes (docs).
pub fn notes() -> &'static str {
    "Incompressible flow on a 2D finite-volume mesh (cell-centred, collocated, Rhie-Chow interpolation).\n\n\
• Static study: steady SIMPLEC (or SIMPLE) iterations until every normalised residual is below the tolerance. Transient study: PISO with the study \
time step (BDF2 or Euler), adaptive number of pressure correctors.\n\
• Convection: linear upwind (2nd order), bounded central (Gamma NVD), central or upwind, by deferred correction. Diffusion with over-relaxed \
non-orthogonal correction; least-squares gradients, Gauss gradient for the pressure force.\n\
• Turbulence: k-ω SST (Menter 2003), GEKO (Menter, Matyushenko & Lechner 2020; Menter & Matyushenko 2025; \
C_SEP, C_NW, C_MIX, C_JET, QCR2000 C_CORNER, Smirnov–Menter curvature C_CURV) or the SSG/LRR-ω Reynolds-stress model \
(NASA TMR SSG/LRR-RSM-w2012-SD). Automatic wall treatment for any first-cell y⁺ (blended ω, wall viscosity from Reichardt's law of the wall) or Low-Re \
(y⁺ ≲ 1). The y⁺ of the first cells is reported as a metric.\n\
• Transition: Menter's one-equation γ model (2015) with SST or GEKO; resolve the wall (y⁺ ≲ 1) and give the inlet turbulence of the experiment.\n\
• DDES shielding (Transient, hybrid RANS-LES): ν_t = f_s ν_RANS + (1 − f_s) ν_LES with DDES shielding f_s and a WALE or Smagorinsky subgrid model; the shielding function f_s \
is a field result.\n\
• Energy: passive temperature, or Boussinesq buoyancy −β (T − T_ref) g with the gravity given in the model plane.\n\
• Radiation: discrete ordinates (level-symmetric S4 / S6 / S8, step scheme) in a gray absorbing and scattering medium, solved every few iterations \
or time steps for the current temperature; its source −∇·q_r enters the energy equation linearised in T. Fixed-temperature walls are diffuse gray \
(a bound geometry can give each side its own emissivity), \
adiabatic and heat-flux walls re-radiate, inlets and outlets are black openings. Results: radiative and total wall heat flow, net emission of the \
medium and the radiation power balance, incident radiation G and radiative source fields.\n\
• Built-in geometries are structured quadrilateral meshes; a bound 2D geometry is meshed with triangles (less accurate per cell: about twice the \
cells for the same error).\n\
• Fields view: speed, velocity components, pressure, k, ω, ν_t and T at the mesh vertices; Transient runs list the stored output times on the \
frequency axis (values in s).\n\
• Shape (adjoint): a cos² bump of height a, centre x₀ and half-width w on the bottom wall of the channel, morphed into the mesh with radial basis \
functions. In a laminar Static study the discrete adjoint gives the pressure drop, the wall forces and the outlet non-uniformity with their \
derivatives with respect to a, x₀ and w (metrics 'adjoint …' and 'd(adjoint …)/d(bump_…)'); define_optimization uses them as the gradient.\n\
• Cavitation: Schnerr-Sauer or Zwart-Gerber-Belamri vapour transport on the converged flow (one-way: the vapour does not act on the flow), with \
the absolute pressure p + p_ref_abs.\n\
• The component runs on its own: it cannot be mixed with other components in one model."
}

// ------------------------------------------------------------------------------------ setup

struct Setup {
    name: String,
    shape: String,
    solver: FlowSolver,
    probe: V3,
    profile_x: f64,
    store_fields: bool,
    /// full channel height (hydraulic diameter 2H) or half height (4H); step height
    h_ref: f64,
    /// inlet mean velocity (inlet cases), wall speed (cavity)
    u_ref: f64,
    /// patch indices
    inlets: Vec<usize>,
    outlets: Vec<usize>,
    walls: Vec<usize>,
}

fn fail(name: &str, msg: impl std::fmt::Display) -> String {
    format!("{name}: {msg}")
}

fn pos(p: &P, key: &str) -> Result<f64, String> {
    let v = p.num(key)?;
    if !(v > 0.0 && v.is_finite()) {
        return Err(fail(&p.comp.name, format!("'{key}' must be positive (got {v})")));
    }
    Ok(v)
}

/// Mesh of a bound 2D geometry asset (triangles) with the patches left / right / bottom / top / other.
fn geometry_mesh(p: &P, h: f64, depth: f64) -> Result<Mesh, String> {
    let name = &p.comp.name;
    let connected_geom = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["fluid"],
        &["cfd_domain"],
    )
    .into_iter()
    .find_map(|c| c.geom.as_ref());
    let gr = p.comp.geom.as_ref().or(connected_geom).ok_or_else(|| {
        fail(name, "shape 'Geometry' needs a bound 2D geometry asset (on this component or a connected cfd_domain)")
    })?;
    let asset = p.project.geometry(gr.asset_id).ok_or_else(|| fail(name, format!("the bound geometry asset {} does not exist", gr.asset_id)))?;
    if asset.dim != crate::geom::GeomDim::D2 {
        return Err(fail(name, format!("the geometry '{}' is not 2D", asset.name)));
    }
    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
    let mut spec = asset.effective_mesh_spec();
    spec.enabled = true;
    spec.shape = crate::fe::ElemShape::Tri3;
    spec.size = h;
    spec.min_size = (0.25 * h).min(spec.min_size.max(1e-9));
    let fm = crate::geom::mesh::mesh_asset_with_spec(asset, &spec, &env, Some(&p.project.geometries), None)?;
    let r = crate::fe::geom::rot_matrix(asset.plane.rot);
    let o = asset.plane.origin;
    let pts: Vec<[f64; 2]> = fm
        .nodes
        .iter()
        .map(|x| {
            let l = crate::fe::geom::mat_t_vec(r, [x[0] - o[0], x[1] - o[1], x[2] - o[2]]);
            [l[0], l[1]]
        })
        .collect();
    let mut tris = Vec::with_capacity(fm.elems.len());
    for e in &fm.elems {
        if e.len() < 3 {
            return Err(fail(name, "the geometry mesh has an element with fewer than three nodes"));
        }
        tris.push([e[0] as usize, e[1] as usize, e[2] as usize]);
    }
    if tris.len() > MAX_CELLS {
        return Err(fail(name, format!("{} cells (limit {MAX_CELLS}): increase the mesh size", tris.len())));
    }
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for q in &pts {
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let tol = 1e-6 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
    let classify = move |c: V3, n: V3| -> String {
        if (c[0] - lo[0]).abs() < tol && n[0] < -0.99 {
            "left".into()
        } else if (c[0] - hi[0]).abs() < tol && n[0] > 0.99 {
            "right".into()
        } else if (c[1] - lo[1]).abs() < tol && n[1] < -0.99 {
            "bottom".into()
        } else if (c[1] - hi[1]).abs() < tol && n[1] > 0.99 {
            "top".into()
        } else {
            "other".into()
        }
    };
    triangles_2d(&pts, &tris, depth).build(&classify, &[]).map_err(|e| fail(name, e))
}

/// Velocities of the faces of an inlet patch: the profile across the patch (position along its
/// tangent), directed along the inward normal of each face.
fn inlet_velocities(mesh: &Mesh, patch: usize, u_mean: f64, prof: Profile) -> Vec<V3> {
    let faces: Vec<usize> = mesh.patches[patch].faces().collect();
    if faces.is_empty() {
        return vec![];
    }
    let n0 = mesh.normal(faces[0]);
    let t = [-n0[1], n0[0], 0.0];
    let (mut smin, mut smax) = (f64::MAX, f64::MIN);
    for &f in &faces {
        for &v in &mesh.face_nodes[f] {
            let s = dot(mesh.points[v], t);
            smin = smin.min(s);
            smax = smax.max(s);
        }
    }
    let w = (smax - smin).max(1e-300);
    let speeds: Vec<f64> = faces.iter().map(|&f| prof.value(u_mean, dot(mesh.face_center[f], t) - smin, w)).collect();
    // rescale so that the discrete inflow equals u_mean × area (the face-centre samples of a curved
    // profile integrate it with the midpoint rule, O(h²) off); not for the power law, whose input is
    // the free-stream speed
    let area: f64 = faces.iter().map(|&f| mesh.mag_sf[f]).sum();
    let flow: f64 = faces.iter().zip(&speeds).map(|(&f, u)| u * mesh.mag_sf[f]).sum();
    let sc = if prof == Profile::Parabolic && flow.abs() > 1e-300 { u_mean * area / flow } else { 1.0 };
    faces
        .iter()
        .zip(&speeds)
        .map(|(&f, &u)| {
            let n = mesh.normal(f);
            [-n[0] * u * sc, -n[1] * u * sc, 0.0]
        })
        .collect()
}

fn setup(p: &P, study: StudyKind) -> Result<Setup, String> {
    let name = p.comp.name.clone();
    let shape = p.choice("shape");
    if !SHAPES.contains(&shape.as_str()) {
        return Err(fail(&name, format!("unknown geometry '{shape}'")));
    }
    let depth = pos(p, "depth")?;
    let periodic = shape == "Channel" && p.boolean("periodic");
    let half = shape == "Channel" && p.boolean("half");
    let turb_ix = TURB.iter().position(|x| *x == p.choice("turbulence")).unwrap_or(0);
    let turbulent = turb_ix > 0;
    let energy = p.boolean("energy");
    let connected_cfd = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["fluid"],
        &["cfd_domain"],
    )
    .into_iter()
    .next();
    let connected_inlet = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["fluid"],
        &["cfd_inlet"],
    )
    .into_iter()
    .next();
    let (mesh, h_ref) = match shape.as_str() {
        "Channel" | "Lid-driven cavity" => {
            let (mut l, mut h) = (pos(p, "length")?, pos(p, "height")?);
            if let Some(dom) = connected_cfd
                && let Some([bx, by, _]) = analysis_map::part_bbox_dims(p.project, p.case, dom)
            {
                if !analysis_map::is_param_driven(p.comp, "length") && bx > 1e-6 {
                    l = bx;
                }
                if !analysis_map::is_param_driven(p.comp, "height") && by > 1e-6 {
                    h = by;
                }
            }
            let (nx, ny) = (p.int("nx")?.max(1) as usize, p.int("ny")?.max(1) as usize);
            if nx * ny > MAX_CELLS {
                return Err(fail(&name, format!("{} cells (limit {MAX_CELLS})", nx * ny)));
            }
            let g = pos(p, "grading")?;
            let m = if shape == "Channel" { cases::channel(l, h, nx, ny, g, periodic, half, depth) } else { cases::cavity(l, h, nx, ny, g, depth) };
            (m.map_err(|e| fail(&name, e))?, h)
        }
        "Backward-facing step" => {
            let hs = pos(p, "step_h")?;
            let ht = pos(p, "chan_h")?;
            let n = p.int("n_step")?.max(4) as usize;
            let m = cases::backward_step(hs, ht, pos(p, "l_up")?, pos(p, "l_down")?, n, depth).map_err(|e| fail(&name, e))?;
            if m.n_cells() > MAX_CELLS {
                return Err(fail(&name, format!("{} cells (limit {MAX_CELLS}): fewer cells across the step", m.n_cells())));
            }
            (m, hs)
        }
        "Flat plate" => {
            let (mut l, mut h, l_up, y1) = (pos(p, "length")?, pos(p, "height")?, pos(p, "l_up")?, pos(p, "y1")?);
            if let Some(dom) = connected_cfd
                && let Some([bx, by, _]) = analysis_map::part_bbox_dims(p.project, p.case, dom)
            {
                if !analysis_map::is_param_driven(p.comp, "length") && bx > 1e-6 {
                    // The flat-plate domain spans [-l_up, l], so a wired fluid box of width bx > l_up
                    // supplies total domain length (l_up + l); subtract l_up to recover plate length l.
                    l = if bx > l_up + 1e-6 { bx - l_up } else { bx };
                }
                if !analysis_map::is_param_driven(p.comp, "height") && by > 1e-6 {
                    h = by;
                }
            }
            let (nx, ny) = (p.int("nx")?.max(4) as usize, p.int("ny")?.max(4) as usize);
            let nx_up = (nx / 12).max(6);
            if (nx + nx_up) * ny > MAX_CELLS {
                return Err(fail(&name, format!("{} cells (limit {MAX_CELLS})", (nx + nx_up) * ny)));
            }
            // first streamwise cell at the leading edge: a tenth of the mean cell length
            let m = cases::flat_plate(l_up, l, h, nx_up, nx, ny, y1.min(0.5 * h / ny as f64), 0.1 * l / nx as f64, depth).map_err(|e| fail(&name, e))?;
            (m, l)
        }
        _ => (geometry_mesh(p, pos(p, "mesh_h")?, depth)?, 0.0),
    };
    let mesh = super::shape_adjoint::morph_mesh(p, mesh).map_err(|e| fail(&name, e))?;
    let mut rho = pos(p, "rho")?;
    let mut mu = pos(p, "mu")?;
    let mut u_in = p.num("u_in")?;
    if let Some(dom) = connected_cfd {
        let f_preset = analysis_map::eval_comp_choice(p.project, p.case, dom, "fluid");
        if let Some([r_p, nu_p, _, _, _]) = crate::cfd::defs::fluid_props(&f_preset) {
            if !analysis_map::is_param_driven(p.comp, "rho") {
                rho = r_p;
            }
            if !analysis_map::is_param_driven(p.comp, "mu") {
                mu = r_p * nu_p;
            }
        } else {
            if !analysis_map::is_param_driven(p.comp, "rho")
                && let Some(r_c) = analysis_map::eval_explicit_num(p.project, p.case, dom, "rho")
                && r_c > 0.0
            {
                rho = r_c;
            }
            if !analysis_map::is_param_driven(p.comp, "mu")
                && let Some(nu_c) = analysis_map::eval_explicit_num(p.project, p.case, dom, "nu")
                && nu_c > 0.0
            {
                mu = rho * nu_c;
            }
        }
        if !analysis_map::is_param_driven(p.comp, "u_in") {
            let u_dom = match dom.params.get("u_inf") {
                Some(crate::model::Value::Vec3(_)) => {
                    let uv = crate::topopt::map_extract::eval_vec3(p.project, p.case, dom, "u_inf");
                    Some(uv[0].hypot(uv[1]))
                }
                _ => analysis_map::eval_fn0(p.project, p.case, dom, "u_inf").map(f64::abs),
            };
            if let Some(umag) = u_dom
                && umag > 0.0
            {
                u_in = umag;
            }
        }
    }
    if let Some(inl) = connected_inlet
        && !analysis_map::is_param_driven(p.comp, "u_in")
        && let Some(spd) = analysis_map::eval_explicit_num(p.project, p.case, inl, "speed")
        && spd > 0.0
    {
        u_in = spd;
    }
    let prof = match PROFILES.iter().position(|x| *x == p.choice("profile")).unwrap_or(0) {
        1 => Profile::Parabolic,
        2 => Profile::PowerLaw { delta: pos(p, "delta_in")? },
        _ => Profile::Uniform,
    };
    let (k_in, w_in) = if turbulent { cases::inlet_k_omega(u_in, p.num("tu")?.max(1e-4), pos(p, "l_turb")?) } else { (0.0, 1.0) };
    let t_in = if energy { p.num("t_in")? } else { 293.15 };
    let patch_kinds: Vec<&str> = mesh
        .patches
        .iter()
        .map(|patch| match (shape.as_str(), patch.name.as_str()) {
            ("Geometry", side) => {
                let key = SIDES.iter().find(|s| s.0 == side).map(|s| s.1).unwrap_or("bc_other");
                match SIDE_BC.iter().position(|x| *x == p.choice(key)).unwrap_or(0) {
                    1 => "inlet",
                    2 => "outlet",
                    3 => "symmetry",
                    4 => "lid",
                    _ => "wall",
                }
            }
            (_, "inlet") => "inlet",
            (_, "outlet") => "outlet",
            (_, "symmetry") => "symmetry",
            (_, "lid") => "lid",
            _ => "wall",
        })
        .collect();
    let wall_area: f64 = patch_kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| matches!(**k, "wall" | "lid"))
        .flat_map(|(pi, _)| mesh.patches[pi].faces())
        .map(|f| mesh.mag_sf[f])
        .sum();
    let thermal = if !energy {
        Thermal::Adiabatic
    } else {
        let th_bcs = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["thermal"],
            &["th_temperature", "th_heat_source", "temperature_bc", "heat_flux_bc", "th_convection", "convection_bc"],
        );
        // Wired thermal boundary components take precedence over local/default `t_wall` and `q_wall`
        // unless `t_wall` / `q_wall` is directly driven by a parametric case sweep.
        match WALL_THERMAL.iter().position(|x| *x == p.choice("wall_thermal")).unwrap_or(0) {
            1 => {
                let tw = if !analysis_map::is_param_driven(p.comp, "t_wall")
                    && let Some(tv) = th_bcs
                        .iter()
                        .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
                {
                    tv
                } else {
                    p.num("t_wall")?
                };
                Thermal::Temperature(tw)
            }
            2 => {
                let power_mode = HEAT_SPEC.iter().position(|x| *x == p.choice("q_wall_mode")).unwrap_or(0) == 1;
                let to_flux = |val: f64| if power_mode && wall_area > 0.0 { val / wall_area } else { val };
                let qw = if !analysis_map::is_param_driven(p.comp, "q_wall")
                    && let Some(qv) = th_bcs.iter().find_map(|c| match c.kind.as_str() {
                        "heat_flux_bc" => analysis_map::eval_fn0(p.project, p.case, c, "q"),
                        "th_heat_source" => analysis_map::eval_fn0(p.project, p.case, c, "P").map(to_flux),
                        _ => None,
                    })
                {
                    qv
                } else {
                    to_flux(p.num("q_wall")?)
                };
                Thermal::HeatFlux(qw)
            }
            _ => Thermal::Adiabatic,
        }
    };
    let u_wall = p.vec3("u_wall")?;
    let u_wall = [u_wall[0], u_wall[1], 0.0];
    let p_out = p.num("p_out")?;
    let mut bcs = Vec::with_capacity(mesh.patches.len());
    let (mut inlets, mut outlets, mut walls) = (vec![], vec![], vec![]);
    for (pi, &kind) in patch_kinds.iter().enumerate() {
        bcs.push(match kind {
            "inlet" => {
                inlets.push(pi);
                PatchBc::Inlet { u: inlet_velocities(&mesh, pi, u_in, prof), k: k_in, omega: w_in, t: t_in }
            }
            "outlet" => {
                outlets.push(pi);
                PatchBc::Outlet { p: p_out }
            }
            "symmetry" => PatchBc::Symmetry,
            "lid" => {
                walls.push(pi);
                PatchBc::Wall { u: u_wall, thermal }
            }
            _ => {
                walls.push(pi);
                PatchBc::Wall { u: [0.0; 3], thermal }
            }
        });
    }
    if walls.is_empty() && turbulent {
        return Err(fail(&name, "the turbulence models need at least one wall (wall distance)"));
    }
    let mut set = Settings {
        rho,
        mu,
        turbulence: match turb_ix {
            1 => Turbulence::KOmegaSst,
            2 => Turbulence::Geko,
            3 => Turbulence::ReynoldsStress,
            _ => Turbulence::Laminar,
        },
        turb: TurbOptions {
            geko: GekoCoeffs {
                c_sep: p.num("geko_csep")?.clamp(0.7, 2.5),
                c_nw: p.num("geko_cnw")?.clamp(-2.0, 2.0),
                c_mix: p.num("geko_cmix")?.clamp(0.0, 1.0),
                c_jet: p.num("geko_cjet")?.clamp(0.0, 1.0),
                c_corner: p.num("geko_ccorner")?.clamp(0.0, 1.5),
                c_curv: p.num("geko_ccurv")?.clamp(0.0, 1.5),
            },
            transition: if (turb_ix == 1 || turb_ix == 2) && p.boolean("transition") { Transition::Gamma } else { Transition::None },
            hybrid: if (turb_ix == 1 || turb_ix == 2) && study == StudyKind::Transient && is_ddes(&p.choice("hybrid")) { Hybrid::Ddes } else { Hybrid::Rans },
            sgs: if p.choice("sgs") == SGS[1] { Sgs::Smagorinsky } else { Sgs::Wale },
            ..TurbOptions::default()
        },
        wall: if p.choice("wall_treat") == WALL_TREAT[1] { WallTreatment::LowRe } else { WallTreatment::Automatic },
        algorithm: if p.choice("algorithm") == "SIMPLE" { Algorithm::Simple } else { Algorithm::Simplec },
        scheme: match SCHEMES.iter().position(|x| *x == p.choice("scheme")).unwrap_or(0) {
            1 => ConvScheme::BoundedCentral,
            2 => ConvScheme::Central,
            3 => ConvScheme::Upwind,
            _ => ConvScheme::LinearUpwind,
        },
        energy,
        ..Settings::default()
    };
    if energy {
        set.cp = pos(p, "cp")?;
        set.conductivity = pos(p, "k_th")?;
        if p.boolean("boussinesq") {
            let g = p.vec3("gravity")?;
            set.boussinesq = Some(Boussinesq { beta: p.num("beta")?, t_ref: p.num("t_ref")?, g: [g[0], g[1], 0.0] });
        }
    }
    set.alpha_u = p.num("alpha_u")?.clamp(0.05, 1.0);
    set.alpha_p = p.num("alpha_p")?.clamp(0.01, 1.0);
    let user_nonorth = p.int("n_nonorth")?.max(0) as usize;
    set.n_nonorth = user_nonorth.max(if mesh.max_nonorth_deg > 5.0 { 1 } else { 0 });
    if study == StudyKind::Transient {
        set.time_scheme = if p.choice("time_scheme") == TIME_SCHEMES[0] { TimeScheme::Euler } else { TimeScheme::Bdf2 };
        set.n_corr = p.int("n_corr")?.max(1) as usize;
    }
    if periodic {
        set.body_force = [p.num("dpdx")? / rho, 0.0, 0.0];
    }
    let rest = p.boolean("init_rest") || inlets.is_empty();
    let init = Init { u: if rest { [0.0; 3] } else { [u_in, 0.0, 0.0] }, p: p_out, k: if turbulent { k_in.max(1e-8) } else { 0.0 }, omega: if turbulent { w_in.max(1e-3) } else { 1.0 }, t: t_in };
    let u_ref = if shape == "Lid-driven cavity" { norm(u_wall) } else if inlets.is_empty() { 0.0 } else { u_in.abs() };
    let mut solver = FlowSolver::new(mesh, set, bcs, init).map_err(|e| fail(&name, e))?;
    let ps: Box<dyn LinearSolver> = match p.choice("p_solver").as_str() {
        "DIC-PCG" => Box::new(Pcg),
        "CG + AMG" => Box::new(AmgCg::default()),
        "Direct (sparse LU)" => Box::new(DirectLu),
        _ => {
            if solver.mesh.n_cells() <= AUTO_DIRECT_MAX_CELLS_2D {
                Box::new(DirectLu)
            } else {
                Box::new(AmgCg::default())
            }
        }
    };
    solver.p_solver = ps;
    if energy && p.choice("radiation") == RADIATION[1] {
        let n = match RAD_QUAD.iter().position(|x| *x == p.choice("rad_quad")).unwrap_or(1) {
            0 => 4,
            2 => 8,
            _ => 6,
        };
        let kappa = p.num("rad_kappa")?;
        let sigma_s = p.num("rad_sigma_s")?;
        if !(kappa >= 0.0 && sigma_s >= 0.0) {
            return Err(fail(&name, "radiation: the absorption and scattering coefficients must not be negative"));
        }
        let eps = p.num("rad_eps")?;
        if !(eps > 0.0 && eps <= 1.0) {
            return Err(fail(&name, format!("radiation: the wall emissivity {eps} lies outside (0, 1]")));
        }
        // per patch: the side's own emissivity on a bound geometry, else rad_eps
        let mut emissivity = Vec::with_capacity(solver.mesh.patches.len());
        for patch in &solver.mesh.patches {
            let side_key = if shape == "Geometry" { RAD_EPS_SIDES.iter().find(|s| s.0 == patch.name).map(|s| s.1) } else { None };
            let e = match side_key {
                Some(k) => {
                    let v = p.num(k)?;
                    if v > 1.0 {
                        return Err(fail(&name, format!("radiation: the emissivity {v} of side '{}' lies outside (0, 1]", patch.name)));
                    }
                    if v > 0.0 { v } else { eps }
                }
                None => eps,
            };
            emissivity.push(e);
        }
        let interval = p.int("rad_interval")?.max(1) as usize;
        solver.enable_radiation(Quadrature::LevelSymmetric(n), Spectral::Gray { kappa }, sigma_s, emissivity, interval).map_err(|e| fail(&name, e))?;
    }
    let probe = p.vec3("probe")?;
    Ok(Setup {
        name,
        shape,
        solver,
        probe: [probe[0], probe[1], 0.0],
        profile_x: p.num("profile_x")?,
        store_fields: p.boolean("store_fields"),
        h_ref,
        u_ref,
        inlets,
        outlets,
        walls,
    })
}

// ------------------------------------------------------------------------------------ output

fn push_channel(res: &mut CaseResult, comp: &str, name: &str, unit: &str, data: Vec<f64>) {
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(data);
}

fn metric(res: &mut CaseResult, comp: &str, name: impl Into<String>, v: f64, unit: &str) {
    res.metrics.push((comp.to_string(), name.into(), v, unit.to_string()));
}

#[allow(clippy::too_many_arguments)]
fn curve(res: &mut CaseResult, comp: &str, name: impl Into<String>, x_name: &str, x_unit: &str, unit: &str, x: Vec<f64>, y: Vec<f64>, log_y: bool) {
    if x.len() < 2 {
        return;
    }
    res.curves.push(Curve { comp: comp.into(), name: name.into(), x_name: x_name.into(), x_unit: x_unit.into(), unit: unit.into(), x, y, log_x: false, log_y, domain: CurveDomain::Other });
}

/// Scalar result quantities recorded per output time: (name, unit).
fn channel_names(s: &Setup) -> Vec<(&'static str, &'static str)> {
    let set = &s.solver.set;
    let mut v = vec![("u probe", "m/s"), ("v probe", "m/s"), ("p probe", "Pa"), ("speed max", "m/s")];
    if set.turbulent() {
        v.push(("k probe", "m²/s²"));
    }
    if set.energy {
        v.push(("T probe", "K"));
        v.push(("wall heat flow into the fluid", "W"));
    }
    if set.energy && s.solver.radiation.is_some() {
        v.push(("wall radiative heat flow into the domain", "W"));
        v.push(("total wall heat flow (conduction + radiation)", "W"));
        v.push(("radiative heat flow in through inlets and outlets", "W"));
        v.push(("net radiative emission of the medium", "W"));
        v.push(("radiation power balance error", "W"));
    }
    if !s.inlets.is_empty() {
        v.push(("inlet volume flow", "m³/s"));
        v.push(("inlet mass flow", "kg/s"));
    }
    if !s.inlets.is_empty() && !s.outlets.is_empty() {
        v.push(("pressure drop inlet-outlet", "Pa"));
    }
    if !s.walls.is_empty() {
        v.push(("wall shear force x", "N"));
        v.push(("wall shear force y", "N"));
    }
    v.push(("mass imbalance (max cell, relative)", "-"));
    v
}

fn channel_values(s: &Setup) -> Vec<f64> {
    let sv = &s.solver;
    let set = &sv.set;
    let mesh = &sv.mesh;
    let mut v = vec![sv.sample(0, s.probe), sv.sample(1, s.probe), sv.sample(3, s.probe), sv.speed().iter().copied().fold(0.0, f64::max)];
    if set.turbulent() {
        v.push(sv.sample(4, s.probe));
    }
    if set.energy {
        v.push(sv.sample(6, s.probe));
        let q: f64 = s.walls.iter().flat_map(|&w| mesh.patches[w].faces()).map(|f| sv.wall_heat_flux(f) * mesh.mag_sf[f]).sum();
        v.push(q);
        if let Some(rad) = &sv.radiation {
            // radiative heat flows into the domain [W]; balance: emission of the medium = Σ net flux into the boundaries
            let flow = |ps: &[usize]| -> f64 { ps.iter().flat_map(|&w| mesh.patches[w].faces()).map(|f| sv.wall_radiative_flux(f) * mesh.mag_sf[f]).sum() };
            let qw = flow(&s.walls);
            let open = flow(&s.inlets) + flow(&s.outlets);
            let (pm, pb) = rad.last.as_ref().map_or((0.0, 0.0), |r| (r.power_medium, r.power_boundary));
            v.extend([qw, q + qw, open, pm, pm - pb]);
        }
    }
    if !s.inlets.is_empty() {
        let q: f64 = -s.inlets.iter().map(|&i| sv.patch_flow(i)).sum::<f64>();
        v.push(q);
        v.push(q * set.rho);
    }
    if !s.inlets.is_empty() && !s.outlets.is_empty() {
        let pm = |ps: &[usize]| {
            let a: f64 = ps.iter().flat_map(|&i| mesh.patches[i].faces()).map(|f| mesh.mag_sf[f]).sum();
            ps.iter().map(|&i| sv.patch_mean_pressure(i) * mesh.patches[i].faces().map(|f| mesh.mag_sf[f]).sum::<f64>()).sum::<f64>() / a.max(1e-300)
        };
        v.push(pm(&s.inlets) - pm(&s.outlets));
    }
    if !s.walls.is_empty() {
        let mut fx = 0.0;
        let mut fy = 0.0;
        for f in s.walls.iter().flat_map(|&w| mesh.patches[w].faces()) {
            let t = sv.wall_shear(f);
            fx += t[0] * mesh.mag_sf[f];
            fy += t[1] * mesh.mag_sf[f];
        }
        v.push(fx);
        v.push(fy);
    }
    v.push(sv.max_mass_imbalance());
    v
}

/// Cells cut by the vertical line x = x0 (2D), sorted by y, with the sample point (x0, y_c).
fn column(mesh: &Mesh, x0: f64) -> Vec<(usize, V3, f64)> {
    let mut out = Vec::new();
    for (c, nodes) in mesh.cell_nodes.iter().enumerate() {
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        let (mut ylo, mut yhi) = (f64::MAX, f64::MIN);
        for &n in nodes {
            lo = lo.min(mesh.points[n][0]);
            hi = hi.max(mesh.points[n][0]);
            ylo = ylo.min(mesh.points[n][1]);
            yhi = yhi.max(mesh.points[n][1]);
        }
        if x0 >= lo && x0 < hi {
            out.push((c, [x0, mesh.cell_center[c][1], 0.0], yhi - ylo));
        }
    }
    out.sort_by(|a, b| a.1[1].partial_cmp(&b.1[1]).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Cells cut by the horizontal line y = y0, sorted by x.
fn row(mesh: &Mesh, y0: f64) -> Vec<(usize, V3)> {
    let mut out = Vec::new();
    for (c, nodes) in mesh.cell_nodes.iter().enumerate() {
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for &n in nodes {
            lo = lo.min(mesh.points[n][1]);
            hi = hi.max(mesh.points[n][1]);
        }
        if y0 >= lo && y0 < hi {
            out.push((c, [mesh.cell_center[c][0], y0, 0.0]));
        }
    }
    out.sort_by(|a, b| a.1[0].partial_cmp(&b.1[0]).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Field `which` reconstructed at the sample points of cells (value + gradient · offset).
fn reconstruct(sv: &FlowSolver, which: usize, pts: &[(usize, V3)]) -> Vec<f64> {
    let g = sv.gradient(which);
    let (phi, sc): (&[f64], f64) = match which {
        0..=2 => (&sv.f.u[which], 1.0),
        3 => (&sv.f.p, sv.set.rho),
        4 => (&sv.f.k, 1.0),
        5 => (&sv.f.omega, 1.0),
        _ => (&sv.f.t, 1.0),
    };
    pts.iter().map(|&(c, x)| sc * (phi[c] + dot(g[c], sub(x, sv.mesh.cell_center[c])))).collect()
}

/// Bottom-wall faces (outward normal along −y) of the wall patches, sorted by x.
fn bottom_faces(s: &Setup) -> Vec<usize> {
    let mesh = &s.solver.mesh;
    let mut v: Vec<usize> = s.walls.iter().flat_map(|&w| mesh.patches[w].faces()).filter(|&f| mesh.normal(f)[1] < -0.7).collect();
    v.sort_by(|a, b| mesh.face_center[*a][0].partial_cmp(&mesh.face_center[*b][0]).unwrap_or(std::cmp::Ordering::Equal));
    v
}

fn final_outputs(s: &Setup, res: &mut CaseResult, log: &mut dyn FnMut(String)) {
    let sv = &s.solver;
    let set = &sv.set;
    let mesh = &sv.mesh;
    let name = s.name.as_str();
    let nu = set.nu();
    // velocity profile u(y) at the profile station
    let col: Vec<(usize, V3)> = column(mesh, s.profile_x).into_iter().map(|(c, x, _)| (c, x)).collect();
    if col.len() > 1 {
        let ys: Vec<f64> = col.iter().map(|c| c.1[1]).collect();
        curve(res, name, format!("u(y) at x = {} m", crate::model::fmt_num(s.profile_x)), "y", "m", "m/s", ys.clone(), reconstruct(sv, 0, &col), false);
        if set.turbulent() {
            let nut: Vec<f64> = col.iter().map(|c| sv.f.nut[c.0]).collect();
            curve(res, name, format!("ν_t(y) at x = {} m", crate::model::fmt_num(s.profile_x)), "y", "m", "m²/s", ys.clone(), nut, false);
        }
        if set.energy {
            curve(res, name, format!("T(y) at x = {} m", crate::model::fmt_num(s.profile_x)), "y", "m", "K", ys, reconstruct(sv, 6, &col), false);
        }
    }
    // wall shear along the bottom wall
    let bf = bottom_faces(s);
    if bf.len() > 1 {
        let xs: Vec<f64> = bf.iter().map(|&f| mesh.face_center[f][0]).collect();
        let tx: Vec<f64> = bf.iter().map(|&f| sv.wall_shear(f)[0]).collect();
        curve(res, name, "wall shear stress τ_x along the bottom wall", "x", "m", "Pa", xs.clone(), tx.clone(), false);
        if set.energy && sv.radiation.is_some() {
            let qr: Vec<f64> = bf.iter().map(|&f| sv.wall_radiative_flux(f)).collect();
            curve(res, name, "radiative heat flux from the bottom wall into the domain", "x", "m", "W/m²", xs.clone(), qr, false);
        }
        if set.turbulent() {
            let yp: Vec<f64> = bf.iter().map(|&f| sv.y_plus(f)).collect();
            curve(res, name, "first-cell y⁺ along the bottom wall", "x", "m", "-", xs.clone(), yp, false);
        }
        if s.shape == "Backward-facing step" {
            let samples: Vec<(f64, f64)> = xs.iter().copied().zip(tx.iter().copied()).filter(|p| p.0 > 0.0).collect();
            let xr_raw = cases::reattachment(&samples, s.h_ref);
            let xr = if xr_raw.is_finite() {
                xr_raw
            } else {
                let xr_near = cases::reattachment(&samples, 0.0);
                if xr_near.is_finite() { xr_near } else { 0.0 }
            };
            metric(res, name, "reattachment length x_r", xr, "m");
            metric(res, name, "reattachment length x_r / h", xr / s.h_ref, "-");
            if xr > 0.0 {
                log(format!("{name}: reattachment at x_r = {} m = {:.2} h (Driver & Seegmiller 1985: 6.26 h at Re_h = 37 400)", crate::model::fmt_num(xr), xr / s.h_ref));
            } else {
                log(format!("{name}: no recirculation/reattachment detected along floor (x_r = 0 m)"));
            }
        }
    }
    if set.turbulent() && !s.walls.is_empty() {
        let ymax = s.walls.iter().flat_map(|&w| mesh.patches[w].faces()).map(|f| sv.y_plus(f)).fold(0.0, f64::max);
        metric(res, name, "first-cell y⁺ max", ymax, "-");
    }
    match s.shape.as_str() {
        "Channel" => {
            let periodic = s.inlets.is_empty();
            let half = mesh.patch("symmetry").is_some();
            let h = s.h_ref;
            let walls_area: f64 = s.walls.iter().flat_map(|&w| mesh.patches[w].faces()).map(|f| mesh.mag_sf[f]).sum();
            let tau: f64 = s.walls.iter().flat_map(|&w| mesh.patches[w].faces()).map(|f| sv.wall_shear(f)[0] * mesh.mag_sf[f]).sum::<f64>() / walls_area.max(1e-300);
            let ut = (tau.abs() / set.rho).sqrt();
            let delta = if half { h } else { 0.5 * h };
            metric(res, name, "mean wall shear stress", tau, "Pa");
            metric(res, name, "friction velocity u_τ", ut, "m/s");
            metric(res, name, "friction Reynolds number Re_τ", ut * delta / nu, "-");
            let area = mesh.volume() / mesh.depth;
            let l = mesh.points.iter().map(|q| q[0]).fold(f64::MIN, f64::max);
            let ub = (0..mesh.n_cells()).map(|i| sv.f.u[0][i] * mesh.cell_volume[i]).sum::<f64>() / (area * mesh.depth);
            metric(res, name, "bulk velocity", ub, "m/s");
            metric(res, name, "bulk Reynolds number U_b D_h / ν", ub * (if half { 4.0 } else { 2.0 }) * h / nu, "-");
            if !periodic {
                // fully developed pressure gradient between 0.5 L and 0.9 L at mid height
                let ym = 0.5 * h;
                let p1 = sv.sample(3, [0.5 * l, ym, 0.0]);
                let p2 = sv.sample(3, [0.9 * l, ym, 0.0]);
                let g = (p1 - p2) / (0.4 * l);
                metric(res, name, "pressure gradient −dp/dx (0.5 L to 0.9 L)", g, "Pa/m");
                if !set.turbulent() {
                    let exact = if half { 3.0 * set.mu * ub / (h * h) } else { 12.0 * set.mu * ub / (h * h) };
                    metric(res, name, "laminar fully developed −dp/dx (analytic)", exact, "Pa/m");
                }
            }
            // local Nusselt number along the bottom wall (fixed wall temperature)
            if set.energy
                && let Some(PatchBc::Wall { thermal: Thermal::Temperature(tw), .. }) = s.walls.first().map(|&w| &sv.bc[w])
                && bf.len() > 1
            {
                let dh = if half { 4.0 * h } else { 2.0 * h };
                let kth = set.conductivity;
                let (mut xs, mut nus) = (Vec::new(), Vec::new());
                let stride = (bf.len() / 100).max(1);
                for &f in bf.iter().step_by(stride) {
                    let x0 = mesh.face_center[f][0];
                    let colc = column(mesh, x0);
                    let (mut num_, mut den) = (0.0, 0.0);
                    for &(c, _, dy) in &colc {
                        num_ += sv.f.u[0][c] * sv.f.t[c] * dy;
                        den += sv.f.u[0][c] * dy;
                    }
                    if den.abs() < 1e-300 {
                        continue;
                    }
                    let tb = num_ / den;
                    let q = sv.wall_heat_flux(f);
                    let d = tw - tb;
                    if d.abs() > 1e-9 * tw.abs().max(1.0) {
                        xs.push(x0);
                        nus.push(q * dh / (kth * d));
                    }
                }
                if let Some(&nu_end) = xs.iter().zip(&nus).filter(|(x, _)| **x <= 0.9 * l).map(|(_, n)| n).last() {
                    metric(res, name, "Nusselt number at 0.9 L", nu_end, "-");
                }
                curve(res, name, "local Nusselt number Nu = q D_h / (k (T_w − T_b))", "x", "m", "-", xs, nus, false);
            }
        }
        "Lid-driven cavity" => {
            let (lx, ly) = (mesh.points.iter().map(|q| q[0]).fold(f64::MIN, f64::max), mesh.points.iter().map(|q| q[1]).fold(f64::MIN, f64::max));
            let cu = column(mesh, 0.5 * lx).into_iter().map(|(c, x, _)| (c, x)).collect::<Vec<_>>();
            let rv = row(mesh, 0.5 * ly);
            let uw = s.u_ref.max(1e-300);
            let re = uw * lx / nu;
            metric(res, name, "Reynolds number U L / ν", re, "-");
            let uc = reconstruct(sv, 0, &cu);
            let vr = reconstruct(sv, 1, &rv);
            curve(res, name, "u / U on the vertical centreline", "y / H", "-", "-", cu.iter().map(|c| c.1[1] / ly).collect(), uc.iter().map(|v| v / uw).collect(), false);
            curve(res, name, "v / U on the horizontal centreline", "x / L", "-", "-", rv.iter().map(|c| c.1[0] / lx).collect(), vr.iter().map(|v| v / uw).collect(), false);
            if let Some(m) = uc.iter().copied().reduce(f64::min) {
                metric(res, name, "minimum u / U on the vertical centreline", m / uw, "-");
            }
            if (re - 100.0).abs() < 0.5 {
                let pu: Vec<V3> = cases::GHIA_RE100_U[1..16].iter().map(|&(y, _)| [0.5 * lx, y * ly, 0.0]).collect();
                let pv: Vec<V3> = cases::GHIA_RE100_V[1..16].iter().map(|&(x, _)| [x * lx, 0.5 * ly, 0.0]).collect();
                let us = sv.sample_many(0, &pu);
                let vs = sv.sample_many(1, &pv);
                let eu = us.iter().zip(&cases::GHIA_RE100_U[1..16]).map(|(a, b)| (a / uw - b.1).abs()).fold(0.0, f64::max);
                let ev = vs.iter().zip(&cases::GHIA_RE100_V[1..16]).map(|(a, b)| (a / uw - b.1).abs()).fold(0.0, f64::max);
                metric(res, name, "max |u/U − Ghia 1982| (vertical centreline)", eu, "-");
                metric(res, name, "max |v/U − Ghia 1982| (horizontal centreline)", ev, "-");
                curve(res, name, "Ghia et al. 1982: u / U on the vertical centreline", "y / H", "-", "-", cases::GHIA_RE100_U.iter().rev().map(|p| p.0).collect(), cases::GHIA_RE100_U.iter().rev().map(|p| p.1).collect(), false);
                curve(res, name, "Ghia et al. 1982: v / U on the horizontal centreline", "x / L", "-", "-", cases::GHIA_RE100_V.iter().rev().map(|p| p.0).collect(), cases::GHIA_RE100_V.iter().rev().map(|p| p.1).collect(), false);
                log(format!("{name}: Re = 100, max deviation from Ghia et al. (1982): u {eu:.4}, v {ev:.4} (of the lid speed)"));
            }
        }
        "Flat plate" => {
            // skin friction along the plate against the laminar and turbulent correlations
            let u0 = s.u_ref.max(1e-300);
            let q = 0.5 * set.rho * u0 * u0;
            let pts: Vec<(f64, f64)> = bf.iter().map(|&f| (mesh.face_center[f][0] * u0 / nu, sv.wall_shear(f)[0] / q)).filter(|p| p.0 > 0.0).collect();
            if pts.len() > 1 {
                let rex: Vec<f64> = pts.iter().map(|p| p.0).collect();
                curve(res, name, "skin friction C_f along the plate", "Re_x", "-", "-", rex.clone(), pts.iter().map(|p| p.1).collect(), true);
                curve(res, name, "C_f laminar (Blasius 0.664/√Re_x)", "Re_x", "-", "-", rex.clone(), rex.iter().map(|r| cases::cf_blasius(*r)).collect(), true);
                curve(res, name, "C_f turbulent (Schlichting)", "Re_x", "-", "-", rex.clone(), rex.iter().map(|r| cases::cf_schlichting(*r)).collect(), true);
                let re_l = *rex.last().unwrap_or(&0.0);
                metric(res, name, "plate Reynolds number Re_L", re_l, "-");
                // transition onset: first Re_x > 3·10⁴ where C_f exceeds 1.3 × Blasius
                if let Some(p) = pts.iter().find(|p| p.0 > 3e4 && p.1 > 1.3 * cases::cf_blasius(p.0)) {
                    metric(res, name, "transition onset Re_x (C_f > 1.3 Blasius)", p.0, "-");
                    log(format!("{name}: C_f leaves the laminar curve (1.3 × Blasius) at Re_x = {:.3e}", p.0));
                } else if set.turbulent() {
                    log(format!("{name}: C_f stays laminar (below 1.3 × Blasius) along the whole plate"));
                }
                if let Some(p) = pts.iter().rev().find(|p| p.0 <= 0.95 * re_l) {
                    metric(res, name, "C_f / C_f,Schlichting at 0.95 L", p.1 / cases::cf_schlichting(p.0), "-");
                    metric(res, name, "C_f / C_f,Blasius at 0.95 L", p.1 / cases::cf_blasius(p.0), "-");
                }
            }
        }
        _ => {}
    }
}

/// Mesh triangles and boundary lines for the field results.
struct FieldMesh {
    verts: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    lines: Vec<[[f32; 3]; 2]>,
}

fn field_mesh(mesh: &Mesh) -> FieldMesh {
    let verts: Vec<[f32; 3]> = mesh.points.iter().map(|q| [q[0] as f32, q[1] as f32, 0.0]).collect();
    let mut tris = Vec::new();
    for nodes in &mesh.cell_nodes {
        for k in 1..nodes.len().saturating_sub(1) {
            tris.push([nodes[0] as u32, nodes[k] as u32, nodes[k + 1] as u32]);
        }
    }
    let lines = (mesh.n_internal..mesh.n_faces())
        .filter_map(|f| {
            let fn_ = &mesh.face_nodes[f];
            (fn_.len() >= 2).then(|| [verts[fn_[0]], verts[fn_[1]]])
        })
        .collect();
    FieldMesh { verts, tris, lines }
}

/// Vertex values of every stored field quantity: (name, unit, values).
fn vertex_fields(sv: &FlowSolver) -> Vec<(&'static str, &'static str, Vec<f32>)> {
    let mesh = &sv.mesh;
    let pt = |which: usize, phi: &[f64]| -> Vec<f64> {
        let bv = sv.boundary_values(which);
        let fx = sv.boundary_fixed(which);
        ops::cell_to_point(mesh, phi, Some((&bv, &fx)))
    };
    let ux = pt(0, &sv.f.u[0]);
    let uy = pt(1, &sv.f.u[1]);
    let sp: Vec<f64> = ux.iter().zip(&uy).map(|(a, b)| (a * a + b * b).sqrt()).collect();
    let pr: Vec<f64> = pt(3, &sv.f.p).iter().map(|v| v * sv.set.rho).collect();
    let f32v = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
    let mut out = vec![("speed |u|", "m/s", f32v(&sp)), ("velocity u_x", "m/s", f32v(&ux)), ("velocity u_y", "m/s", f32v(&uy)), ("pressure p", "Pa", f32v(&pr))];
    if sv.set.turbulent() {
        out.push(("turbulent kinetic energy k", "m²/s²", f32v(&pt(4, &sv.f.k))));
        out.push(("specific dissipation ω", "1/s", f32v(&pt(5, &sv.f.omega))));
        out.push(("eddy viscosity ν_t", "m²/s", f32v(&ops::cell_to_point(mesh, &sv.f.nut, None))));
        let o = &sv.set.turb;
        if sv.set.turbulence != Turbulence::ReynoldsStress && o.transition == Transition::Gamma {
            out.push(("intermittency γ", "-", f32v(&pt(7, &sv.f.gamma))));
        }
        if sv.set.turbulence != Turbulence::ReynoldsStress && o.hybrid == Hybrid::Ddes {
            out.push(("DDES shielding f_s (1 RANS, 0 LES)", "-", f32v(&ops::cell_to_point(mesh, &sv.f.fs, None))));
        }
        if sv.set.turbulence == Turbulence::ReynoldsStress {
            out.push(("Reynolds stress u'u'", "m²/s²", f32v(&pt(8, &sv.f.r[0]))));
            out.push(("Reynolds stress v'v'", "m²/s²", f32v(&pt(9, &sv.f.r[1]))));
            out.push(("Reynolds stress w'w'", "m²/s²", f32v(&pt(10, &sv.f.r[2]))));
            out.push(("Reynolds stress u'v'", "m²/s²", f32v(&pt(11, &sv.f.r[3]))));
        }
    }
    if sv.set.energy {
        out.push(("temperature T", "K", f32v(&pt(6, &sv.f.t))));
        if let Some(r) = sv.radiation.as_ref().and_then(|r| r.last.as_ref()) {
            out.push(("incident radiation G", "W/m²", f32v(&ops::cell_to_point(mesh, &r.g, None))));
            out.push(("radiative source −∇·q_r", "W/m³", f32v(&ops::cell_to_point(mesh, &r.source, None))));
        }
    }
    out
}

fn push_fields(res: &mut CaseResult, comp: &str, fm: &FieldMesh, probe: V3, times: &[f64], frames: Vec<Vec<(&'static str, &'static str, Vec<f32>)>>) {
    let Some(first) = frames.first() else { return };
    for (k, (fname, unit, _)) in first.iter().enumerate() {
        let values: Vec<Vec<[f32; 2]>> = frames.iter().map(|fr| fr[k].2.iter().map(|&v| [v, 0.0]).collect()).collect();
        res.fields.push(FieldResult {
            comp: comp.into(),
            name: (*fname).into(),
            unit: (*unit).into(),
            freqs: times.to_vec(),
            verts: fm.verts.clone(),
            tris: fm.tris.clone(),
            kinds: vec![0; fm.tris.len()],
            lines: fm.lines.clone(),
            points: vec![[probe[0] as f32, probe[1] as f32, 0.0]],
            values,
            ..Default::default()
        });
    }
}

// ------------------------------------------------------------------------------------ studies

#[allow(clippy::too_many_arguments)]
fn steady(s: &mut Setup, max_iter: usize, tol: f64, res: &mut CaseResult, cancel: &AtomicBool, progress: &mut dyn FnMut(f32), log: &mut dyn FnMut(String)) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let mut hist: Vec<(usize, Residuals)> = Vec::new();
    let mut stopped = false;
    let (it, conv) = s.solver.solve_steady(max_iter, tol, &mut |i, r| {
        hist.push((i, *r));
        if i % 10 == 0 {
            progress((i as f32 / max_iter as f32).min(0.99));
        }
        if cancel.load(Ordering::Relaxed) {
            stopped = true;
            return false;
        }
        true
    });
    if stopped {
        return Err(crate::run::STOPPED.into());
    }
    let last = s.solver.last;
    if let Some(e) = s.solver.radiation.as_ref().and_then(|r| r.error.clone()) {
        return Err(fail(&s.name, e));
    }
    if !last.max().is_finite() {
        return Err(fail(&s.name, format!("the steady iterations diverged after {it} iterations: lower the velocity under-relaxation (now {}) or refine the mesh", s.solver.set.alpha_u)));
    }
    let name = s.name.clone();
    log(format!(
        "{name}: {} after {it} iterations in {:.1} s; residuals u {:.1e}, p {:.1e}{}{}, max cell mass imbalance {:.1e}",
        if conv { "converged" } else { "not converged (iteration limit)" },
        t0.elapsed().as_secs_f64(),
        last.u,
        last.p,
        if s.solver.set.turbulent() { format!(", k {:.1e}, ω {:.1e}", last.k, last.omega) } else { String::new() },
        if s.solver.set.energy { format!(", T {:.1e}", last.t) } else { String::new() },
        s.solver.max_mass_imbalance()
    ));
    if !conv {
        log(format!("warning: {name}: the residuals did not reach the tolerance {tol:.1e} in {max_iter} iterations"));
    }
    log_radiation(&s.solver, &name, log);
    // channels: one sample
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    let names = channel_names(s);
    let vals = channel_values(s);
    for ((n, u), v) in names.iter().zip(&vals) {
        push_channel(res, &name, n, u, vec![*v]);
        metric(res, &name, *n, *v, u);
    }
    metric(res, &name, "iterations", it as f64, "-");
    metric(res, &name, "converged", if conv { 1.0 } else { 0.0 }, "-");
    metric(res, &name, "cells", s.solver.mesh.n_cells() as f64, "-");
    // residual history
    let xs: Vec<f64> = hist.iter().map(|h| h.0 as f64).collect();
    let mut series: Vec<(&str, Vec<f64>)> = vec![("u", hist.iter().map(|h| h.1.u).collect()), ("p", hist.iter().map(|h| h.1.p).collect())];
    if s.solver.set.turbulent() {
        series.push(("k", hist.iter().map(|h| h.1.k).collect()));
        series.push(("ω", hist.iter().map(|h| h.1.omega).collect()));
    }
    if s.solver.set.energy {
        series.push(("T", hist.iter().map(|h| h.1.t).collect()));
    }
    for (n, y) in series {
        curve(res, &name, format!("residual {n}"), "iteration", "-", "-", xs.clone(), y.iter().map(|v| v.max(1e-30)).collect(), true);
    }
    final_outputs(s, res, log);
    if s.store_fields {
        let fm = field_mesh(&s.solver.mesh);
        push_fields(res, &name, &fm, s.probe, &[0.0], vec![vertex_fields(&s.solver)]);
    }
    Ok(())
}

fn transient(s: &mut Setup, project: &Project, res: &mut CaseResult, cancel: &AtomicBool, progress: &mut dyn FnMut(f32), log: &mut dyn FnMut(String)) -> Result<(), String> {
    let st = &project.study;
    let (t_end, dt) = (st.t_end, st.dt);
    if !(t_end > 0.0 && dt > 0.0) {
        return Err(fail(&s.name, "the transient study needs t_end > 0 and dt > 0"));
    }
    let out_dt = if st.out_dt > 0.0 { st.out_dt.max(dt) } else { dt };
    let nsteps = ((t_end / dt) - 1e-9).ceil().max(1.0) as usize;
    let n_out = ((t_end / out_dt).round() as usize).max(1);
    let field_every = n_out.div_ceil(MAX_FIELD_FRAMES).max(1);
    let name = s.name.clone();
    let names = channel_names(s);
    let mut times = vec![0.0];
    let mut cols: Vec<Vec<f64>> = channel_values(s).into_iter().map(|v| vec![v]).collect();
    let mut cfl_col = vec![0.0];
    let mut res_u_col = vec![0.0];
    let mut res_p_col = vec![0.0];
    let mut res_cont_col = vec![0.0];
    let mut res_max_col = vec![0.0];
    let fm = s.store_fields.then(|| field_mesh(&s.solver.mesh));
    let mut ftimes = vec![0.0];
    let mut frames = if s.store_fields { vec![vertex_fields(&s.solver)] } else { vec![] };
    let mut next_out = out_dt;
    let mut n_written = 0usize;
    let t0 = std::time::Instant::now();
    for k in 1..=nsteps {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let h = if k == nsteps { (t_end - s.solver.time).max(1e-12 * dt) } else { dt };
        let r = s.solver.step(h);
        if let Some(e) = s.solver.radiation.as_ref().and_then(|r| r.error.clone()) {
            return Err(fail(&name, e));
        }
        if !r.max().is_finite() || !s.solver.f.u[0].iter().all(|v| v.is_finite()) {
            return Err(fail(&name, format!("the time step diverged at t = {} s: reduce the time step (Courant number)", crate::model::fmt_num(s.solver.time))));
        }
        progress((s.solver.time / t_end) as f32);
        let t = s.solver.time;
        if t >= next_out - 1e-9 * dt || k == nsteps {
            next_out += out_dt;
            n_written += 1;
            times.push(t);
            for (c, v) in cols.iter_mut().zip(channel_values(s)) {
                c.push(v);
            }
            cfl_col.push(courant(&s.solver, h));
            res_u_col.push(r.u);
            res_p_col.push(r.p);
            res_cont_col.push(s.solver.last.continuity);
            res_max_col.push(r.max());
            if s.store_fields && (n_written % field_every == 0 || k == nsteps) {
                ftimes.push(t);
                frames.push(vertex_fields(&s.solver));
            }
        }
    }
    log(format!(
        "{name}: {nsteps} PISO steps of {} s ({} cells) in {:.1} s, {} output times; last continuity error {:.1e}",
        crate::model::fmt_num(dt),
        s.solver.mesh.n_cells(),
        t0.elapsed().as_secs_f64(),
        times.len(),
        s.solver.last.continuity
    ));
    log_radiation(&s.solver, &name, log);
    if res.time.is_empty() {
        res.time = times.clone();
    }
    let n = res.time.len();
    let fit = |mut v: Vec<f64>| {
        v.resize(n, f64::NAN);
        v
    };
    for ((nm, u), col) in names.iter().zip(cols) {
        if let Some(&last) = col.last() {
            metric(res, &name, *nm, last, u);
        }
        push_channel(res, &name, nm, u, fit(col));
    }
    if let Some(c) = cfl_col.iter().copied().reduce(f64::max) {
        metric(res, &name, "Courant number max", c, "-");
    }
    push_channel(res, &name, "Courant number max", "-", fit(cfl_col));
    push_channel(res, "Solver", "FVM momentum residual", "-", fit(res_u_col));
    push_channel(res, "Solver", "FVM pressure residual", "-", fit(res_p_col));
    push_channel(res, "Solver", "FVM continuity error", "-", fit(res_cont_col));
    push_channel(res, "Solver", "FVM max. residual", "-", fit(res_max_col));
    metric(res, &name, "cells", s.solver.mesh.n_cells() as f64, "-");
    final_outputs(s, res, log);
    if let Some(fm) = fm {
        push_fields(res, &name, &fm, s.probe, &ftimes, frames);
    }
    Ok(())
}

/// Log line of the last radiation solve (source iterations, power balance).
fn log_radiation(sv: &FlowSolver, name: &str, log: &mut dyn FnMut(String)) {
    let Some(rad) = &sv.radiation else { return };
    let Some(r) = &rad.last else { return };
    log(format!(
        "{name}: radiation ({} directions): {} source iterations in the last solve{}, net emission of the medium {} W, absorbed by the boundaries {} W",
        rad.solver.n_directions(),
        r.iterations,
        if r.converged { "" } else { " (not converged)" },
        crate::model::fmt_num(r.power_medium),
        crate::model::fmt_num(r.power_boundary)
    ));
    if !r.converged {
        log(format!("warning: {name}: the radiation source iteration did not converge: raise the absorption coefficient or check for nearly closed reflecting enclosures"));
    }
}

/// Largest cell Courant number Σ_f |F_f| Δt / (2 V).
fn courant(sv: &FlowSolver, dt: f64) -> f64 {
    let m = &sv.mesh;
    let mut s = vec![0.0; m.n_cells()];
    for f in 0..m.n_faces() {
        s[m.owner[f]] += sv.f.phi[f].abs();
        if f < m.n_internal {
            s[m.neighbour[f]] += sv.f.phi[f].abs();
        }
    }
    s.iter().zip(&m.cell_volume).map(|(a, v)| 0.5 * a * dt / v).fold(0.0, f64::max)
}

fn run_one(
    comp: &Component,
    project: &Project,
    case: usize,
    study: StudyKind,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
    }
    let p = P { comp, project, case };
    let mut s = setup(&p, study)?;
    let m = &s.solver.mesh;
    log(format!(
        "{}: {} mesh, {} cells, {} faces, max non-orthogonality {:.1}°; {} {}{}",
        s.name,
        s.shape,
        m.n_cells(),
        m.n_faces(),
        m.max_nonorth_deg,
        turb_label(&s.solver.set),
        if study == StudyKind::Transient { "PISO" } else if s.solver.set.algorithm == Algorithm::Simple { "SIMPLE" } else { "SIMPLEC" },
        if s.u_ref > 0.0 && s.h_ref > 0.0 { format!(", Re = {:.4} (reference velocity × length / ν)", s.u_ref * s.h_ref / s.solver.set.nu()) } else { String::new() }
    ));
    match study {
        StudyKind::Static => {
            let max_iter = p.int("max_iter")?.max(1) as usize;
            let tol = p.num("tol")?.max(1e-14);
            steady(&mut s, max_iter, tol, res, cancel, progress, log)?
        }
        StudyKind::Transient => transient(&mut s, project, res, cancel, progress, log)?,
        other => return Err(fail(&s.name, format!("the {other:?} study does not apply to the finite-volume flow solver: use Static (steady) or Transient"))),
    }
    if study == StudyKind::Static {
        super::shape_adjoint::post_steady(&p, &s.solver, res, log)?;
    }
    super::cavitation::flow2d_post(&p, &s.solver, res, log)?;
    Ok(())
}

/// Runs every `fvm_flow_2d` component of the model for `case` with the study of the project, writing
/// channels, metrics, curves and fields into `res`.
pub fn run(project: &Project, case: usize, res: &mut CaseResult, cancel: &AtomicBool, progress: &mut dyn FnMut(f32), log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_fvm(&c.kind)).collect();
    let study = project.study.kind;
    let budget = crate::run::thread_budget();
    if comps.len() <= 1 || budget < 2 {
        for comp in comps {
            run_one(comp, project, case, study, res, cancel, progress, log)?;
        }
        progress(1.0);
        return Ok(());
    }

    // Multiple independent `fvm_flow_2d` components run concurrently under the case's thread budget,
    // merging results and log lines in deterministic component order after join.
    let n_workers = comps.len().min(budget);
    let sub_budget = (budget / n_workers).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<(CaseResult, Vec<String>), String>>>> =
        (0..comps.len()).map(|_| std::sync::Mutex::new(None)).collect();
    let comps_ref = &comps;
    let slots_ref = &slots;
    let next_ref = &next;
    std::thread::scope(|scope| {
        for _ in 0..n_workers {
            scope.spawn(move || {
                crate::run::with_thread_budget(Some(sub_budget), || loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= comps_ref.len() {
                        break;
                    }
                    let mut local_res = crate::run::empty_result(project, case);
                    let mut local_logs = Vec::new();
                    let mut noop_prog = |_: f32| {};
                    let r = run_one(
                        comps_ref[idx],
                        project,
                        case,
                        study,
                        &mut local_res,
                        cancel,
                        &mut noop_prog,
                        &mut |line| local_logs.push(line),
                    )
                    .map(|()| (local_res, local_logs));
                    *slots_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
                });
            });
        }
    });

    for slot in slots {
        let outcome = slot.into_inner().unwrap_or_else(|e| e.into_inner()).expect("fvm component task completed");
        let (local, local_logs) = outcome?;
        for line in local_logs {
            log(line);
        }
        if res.time.is_empty() && !local.time.is_empty() {
            res.time = local.time;
        }
        let target_len = res.time.len();
        for (ch, mut col) in local.channels.into_iter().zip(local.data) {
            if target_len > 0 && col.len() != target_len {
                col.resize(target_len, f64::NAN);
            }
            res.channels.push(ch);
            res.data.push(col);
        }
        res.metrics.extend(local.metrics);
        res.curves.extend(local.curves);
        res.fields.extend(local.fields);
    }
    progress(1.0);
    Ok(())
}

// ------------------------------------------------------------------------------------ model check

/// Model rules of `fvm_flow_2d` components.
pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_fvm(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, c: &Component, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
    let warn = |out: &mut Vec<Issue>, c: &Component, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
    if !fvm_only(project) {
        for &c in &comps {
            err(out, c, "Flow 2D (finite volume) must either run standalone or have all other model components wired to it on the model map".into());
        }
        return;
    }
    let study = project.study.kind;
    for c in comps {
        if !matches!(study, StudyKind::Static | StudyKind::Transient) {
            err(out, c, "Flow 2D (finite volume) needs a Static (steady) or Transient study".into());
        }
        let p = P { comp: c, project, case: 0 };
        super::shape_adjoint::validate(&p, c, study == StudyKind::Static, out);
        super::cavitation::flow2d_validate(&p, c, out);
        let shape = p.choice("shape");
        let positive = |k: &str| p.num(k).map(|v| v > 0.0 && v.is_finite()).unwrap_or(false);
        for k in ["depth", "rho", "mu"] {
            if !positive(k) {
                err(out, c, format!("'{k}' must be positive"));
            }
        }
        match shape.as_str() {
            "Channel" | "Lid-driven cavity" => {
                for k in ["length", "height", "grading"] {
                    if !positive(k) {
                        err(out, c, format!("'{k}' must be positive"));
                    }
                }
                let nx = p.int("nx").unwrap_or(0).max(0) as usize;
                let ny = p.int("ny").unwrap_or(0).max(0) as usize;
                if nx < 1 || ny < 1 {
                    err(out, c, "the cell counts nx and ny must be at least 1".into());
                } else if nx * ny > MAX_CELLS {
                    err(out, c, format!("{} cells exceed the limit of {MAX_CELLS}", nx * ny));
                }
            }
            "Flat plate" => {
                for k in ["length", "height", "l_up", "y1"] {
                    if !positive(k) {
                        err(out, c, format!("'{k}' must be positive"));
                    }
                }
                let nx = p.int("nx").unwrap_or(0).max(0) as usize;
                let ny = p.int("ny").unwrap_or(0).max(0) as usize;
                if nx < 4 || ny < 4 {
                    err(out, c, "the flat plate needs at least 4 cells along x and y".into());
                } else if (nx + (nx / 12).max(6)) * ny > MAX_CELLS {
                    err(out, c, format!("{} cells exceed the limit of {MAX_CELLS}", (nx + (nx / 12).max(6)) * ny));
                }
            }
            "Backward-facing step" => {
                for k in ["step_h", "chan_h", "l_up", "l_down"] {
                    if !positive(k) {
                        err(out, c, format!("'{k}' must be positive"));
                    }
                }
                if p.num("chan_h").unwrap_or(0.0) <= p.num("step_h").unwrap_or(0.0) {
                    err(out, c, "the channel height downstream must be larger than the step height".into());
                }
            }
            "Geometry" => {
                let has_connected_geom = analysis_map::connected_by_kinds(
                    project,
                    c.id,
                    &["fluid"],
                    &["cfd_domain"],
                )
                .iter()
                .any(|dc| dc.geom.is_some());
                if c.geom.is_none() && !has_connected_geom {
                    err(out, c, "geometry 'Geometry' needs a bound 2D geometry asset (on this component or a connected cfd_domain)".into());
                }
                if !positive("mesh_h") {
                    err(out, c, "the mesh size must be positive".into());
                }
                let kinds: Vec<String> = SIDES.iter().map(|s| p.choice(s.1)).collect();
                if !kinds.iter().any(|k| k == "Pressure outlet") {
                    warn(out, c, "no side is a pressure outlet: the pressure level is fixed in one cell (closed domain)".into());
                }
            }
            other => err(out, c, format!("unknown geometry '{other}'")),
        }
        if shape == "Channel" && p.boolean("periodic") && p.num("dpdx").unwrap_or(0.0) == 0.0 {
            warn(out, c, "periodic channel without a driving pressure gradient: the flow stays at rest".into());
        }
        if p.boolean("energy") && p.boolean("boussinesq") && p.num("beta").unwrap_or(0.0) <= 0.0 {
            warn(out, c, "Boussinesq buoyancy with β ≤ 0".into());
        }
        if p.boolean("energy") && p.choice("radiation") == RADIATION[1] {
            let fixed_t = p.choice("wall_thermal") == WALL_THERMAL[1];
            if p.num("t_in").unwrap_or(0.0) <= 0.0 || (fixed_t && p.num("t_wall").unwrap_or(0.0) <= 0.0) {
                err(out, c, "radiation needs absolute temperatures (K): the inlet / initial and wall temperatures must be positive".into());
            }
            let eps = p.num("rad_eps").unwrap_or(0.8);
            if !(eps > 0.0 && eps <= 1.0) {
                err(out, c, format!("the wall emissivity must lie in (0, 1] (got {eps})"));
            }
            if shape == "Geometry" {
                for (side, key, _) in RAD_EPS_SIDES {
                    let v = p.num(key).unwrap_or(-1.0);
                    if v > 1.0 || !v.is_finite() {
                        err(out, c, format!("the emissivity of side '{side}' must lie in (0, 1], or be 0 / negative for the wall emissivity (got {v})"));
                    }
                }
            }
            let (kappa, sigma_s) = (p.num("rad_kappa").unwrap_or(0.0), p.num("rad_sigma_s").unwrap_or(0.0));
            if kappa < 0.0 || sigma_s < 0.0 {
                err(out, c, "the absorption and scattering coefficients must not be negative".into());
            } else if kappa == 0.0 && !fixed_t {
                warn(out, c, "radiation in a transparent medium (κ = 0) with re-radiating walls does not change the temperature".into());
            }
        }
        let au = p.num("alpha_u").unwrap_or(0.7);
        if !(au > 0.0 && au <= 1.0) {
            err(out, c, format!("the velocity under-relaxation must lie in (0, 1] (got {au})"));
        }
        let turb_choice = p.choice("turbulence");
        if turb_choice == TURB[3] && study == StudyKind::Static && au > 0.5 {
            warn(
                out,
                c,
                format!(
                    "SSG/LRR-ω Reynolds stress with velocity under-relaxation α_u = {au} > 0.5 can oscillate in steady SIMPLE/SIMPLEC: use α_u ≤ 0.4 for LRR-IP RSM stability"
                ),
            );
        }
        if turb_choice != TURB[0] && shape == "Lid-driven cavity" {
            warn(out, c, format!("{turb_choice} in a closed cavity: turbulence decays without a source unless the Reynolds number is high"));
        }
        if TURB.iter().position(|x| *x == turb_choice).is_some_and(|i| i == 1 || i == 2) {
            if p.boolean("transition") && p.choice("wall_treat") != WALL_TREAT[1] {
                warn(out, c, "the γ transition model needs a wall-resolving mesh: choose the Low-Re wall treatment and a first-cell y⁺ ≲ 1".into());
            }
            if study == StudyKind::Transient && is_ddes(&p.choice("hybrid")) && p.choice("scheme") == SCHEMES[3] {
                warn(out, c, "DDES shielding with first-order upwind convection damps the resolved eddies: use bounded central or central differencing".into());
            }
        }
        if turb_choice == TURB[2] {
            let csep = p.num("geko_csep").unwrap_or(1.75);
            if !(0.7..=2.5).contains(&csep) {
                warn(out, c, format!("GEKO C_SEP = {csep} lies outside the calibrated range 0.7 … 2.5 (clamped)"));
            }
            let cnw = p.num("geko_cnw").unwrap_or(0.5);
            if !(-2.0..=2.0).contains(&cnw) {
                warn(out, c, format!("GEKO C_NW = {cnw} lies outside the range −2.0 … 2.0 (clamped)"));
            }
            let cmix = p.num("geko_cmix").unwrap_or(0.3);
            if !(0.0..=1.0).contains(&cmix) {
                warn(out, c, format!("GEKO C_MIX = {cmix} lies outside the range 0.0 … 1.0 (clamped)"));
            }
            let cjet = p.num("geko_cjet").unwrap_or(0.9);
            if !(0.0..=1.0).contains(&cjet) {
                warn(out, c, format!("GEKO C_JET = {cjet} lies outside the range 0.0 … 1.0 (clamped)"));
            }
            let ccorner = p.num("geko_ccorner").unwrap_or(1.0);
            if !(0.0..=1.5).contains(&ccorner) {
                warn(out, c, format!("GEKO C_CORNER = {ccorner} lies outside the range 0.0 … 1.5 (clamped)"));
            }
            let ccurv = p.num("geko_ccurv").unwrap_or(1.0);
            if !(0.0..=1.5).contains(&ccurv) {
                warn(out, c, format!("GEKO C_CURV = {ccurv} lies outside the range 0.0 … 1.5 (clamped)"));
            }
        }
        if study == StudyKind::Transient && project.study.dt > 0.0 {
            // rough Courant estimate from the reference velocity and the smallest built-in cell size
            let u = if shape == "Lid-driven cavity" { p.vec3("u_wall").map(norm).unwrap_or(0.0) } else { p.num("u_in").unwrap_or(0.0).abs() };
            let h = match shape.as_str() {
                "Channel" | "Lid-driven cavity" => {
                    let nx = p.int("nx").unwrap_or(1).max(1) as f64;
                    p.num("length").unwrap_or(1.0) / nx
                }
                "Geometry" => p.num("mesh_h").unwrap_or(1.0),
                "Flat plate" => p.num("length").unwrap_or(1.0) / p.int("nx").unwrap_or(1).max(1) as f64,
                _ => f64::INFINITY,
            };
            let co = u * project.study.dt / h;
            if co.is_finite() && co > 5.0 {
                warn(out, c, format!("time step gives a Courant number of about {co:.0} (based on the mean cell size): PISO is accurate below about 1"));
            }
        }
    }
}

/// Whether a `hybrid` attribute value selects the DDES-shielded hybrid RANS-LES model.
fn is_ddes(v: &str) -> bool {
    v == HYBRID[1]
}

/// Short name of the turbulence model for the run log.
fn turb_label(set: &Settings) -> String {
    let base = match set.turbulence {
        Turbulence::Laminar => return "laminar".into(),
        Turbulence::KOmegaSst => "k-ω SST",
        Turbulence::Geko => "GEKO",
        Turbulence::ReynoldsStress => return "SSG/LRR-ω Reynolds stress".into(),
    };
    let mut s = base.to_string();
    if set.turb.transition == Transition::Gamma {
        s.push_str(" + γ transition");
    }
    if set.turb.hybrid == Hybrid::Ddes {
        s.push_str(if set.turb.sgs == Sgs::Wale { " DDES shielding (WALE)" } else { " DDES shielding (Smagorinsky)" });
    }
    s
}
