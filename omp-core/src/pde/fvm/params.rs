//! Typed parameter schemas (`define_params!`) for `fvm_flow_2d` and `fvm_twofluid_2d`.

use super::model::{
    ALGORITHMS, HEAT_SPEC, HYBRID, P_SOLVERS, PROFILES, RAD_QUAD, RADIATION, SCHEMES, SGS, SHAPES, SIDE_BC,
    TIME_SCHEMES, TURB, WALL_THERMAL, WALL_TREAT,
};
use super::twofluid_model::{
    BUBBLE as TF_BUBBLE, DRAGS as TF_DRAGS, HEATED as TF_HEATED, SHAPES as TF_SHAPES, SIDES as TF_SIDES,
};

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
const POWER_LAW: &[&str] = &["Power law 1/7 (turbulent)"];
const FIXED_TEMP: &[&str] = &["Fixed temperature"];
const HEAT_FLUX: &[&str] = &["Heat flux"];
const SIMPLE_ALG: &[&str] = &["SIMPLE"];

const SIDE_BC_HELP: &str = "Boundary condition assigned to this bounding-box side (or interior/curved edges) of the bound 2D geometry: Wall (no-slip), Velocity inlet, Pressure outlet, Symmetry (zero normal velocity and shear), or Moving wall.";
const RAD_EPS_SIDE_HELP: &str = "Emissivity of this side where it is a fixed-temperature wall, in (0, 1]. 0 or negative: the wall emissivity ε above.";

const TF_COLUMN: &[&str] = &["Bubble column"];
const TF_TUBE: &[&str] = &["Heated tube (area-averaged)"];
const TF_SUBCOOL: &[&str] = &["From the subcooling (Kurul-Podowski)"];

crate::define_params! {
    /// Domain, fluid, turbulence/radiation model, and boundary-condition parameters of `fvm_flow_2d`.
    pub struct FvmFlow2dCoreParams {
        shape: choice("Geometry", "Domain", SHAPES, "Channel")
            .help("Channel [0, L] × [0, H]: inlet at x = 0, outlet at x = L, walls at y = 0 and H (or periodic in x, or symmetry at y = 0). \
             Lid-driven cavity [0, L] × [0, H]: the top wall moves with the wall velocity. Backward-facing step: step of height h at x = 0 \
             on the bottom wall, inlet at x = −L_up, outlet at x = L_down. Geometry: the bound 2D geometry asset meshed with triangles, \
             with a boundary condition per side of its bounding box. Flat plate: zero-pressure-gradient plate of length L on y = 0 from the \
             leading edge x = 0, inlet at x = −L_up, slip planes upstream of the plate and at y = H, outlet at x = L; cells cluster at the \
             wall and the leading edge (skin friction versus Re_x against Blasius and Schlichting)."),
        length: num("Length L", "Domain", "m", 2.0)
            .when("shape", CH_CAV_PLATE)
            .help("Flat plate: plate length (leading edge to outlet)."),
        height: num("Height H", "Domain", "m", 0.1)
            .when("shape", CH_CAV_PLATE)
            .help("Full channel height (half channel: the half height, symmetry plane at y = 0). Flat plate: height of the domain above the plate \
             (several boundary-layer thicknesses)."),
        periodic: boolean("Periodic in x (fully developed)", "Domain", false)
            .when("shape", CHANNEL)
            .help("Streamwise periodic channel driven by the pressure gradient below (no inlet / outlet)."),
        dpdx: num("Driving pressure gradient −dp/dx", "Domain", "Pa/m", 1.0)
            .when("shape", CHANNEL)
            .when("periodic", TRUE)
            .help("Streamwise driving pressure drop per unit length −dp/dx applied as a uniform body force (−dp/dx)/ρ in a periodic channel [Pa/m]."),
        half: boolean("Half channel (symmetry at y = 0)", "Domain", false)
            .when("shape", CHANNEL)
            .help("Models only the upper half of a symmetric channel with a slip symmetry plane at y = 0 and a wall at y = H."),
        nx: int("Cells along x", "Domain", 100)
            .when("shape", CH_CAV_PLATE)
            .help("Flat plate: cells along the plate (about 1/12 of them are added upstream)."),
        ny: int("Cells along y", "Domain", 20)
            .when("shape", CH_CAV_PLATE)
            .help("Number of finite-volume cells across the channel, cavity, or boundary-layer height (y direction)."),
        y1: num("First cell height at the plate", "Domain", "m", 5e-5)
            .when("shape", PLATE)
            .help("Cells grow geometrically from the plate. Low-Re wall treatment and the γ transition model need a first-cell y⁺ ≲ 1 (reported as a metric)."),
        grading: num("Cell size ratio centre / wall", "Domain", "-", 1.0)
            .when("shape", CH_CAV)
            .help("1: uniform; > 1 clusters the cells at the walls (turbulent channels: choose it for the first-cell y⁺ wanted)."),
        step_h: num("Step height h", "Domain", "m", 0.0127)
            .when("shape", STEP)
            .help("Height h of the backward-facing step drop on the bottom wall at x = 0 [m]."),
        chan_h: num("Channel height downstream", "Domain", "m", 0.1143)
            .when("shape", STEP)
            .help("Height behind the step (the inlet channel is this minus h)."),
        l_up: num("Inlet length upstream", "Domain", "m", 0.0508)
            .when("shape", STEP_PLATE)
            .help("Domain length upstream of the step (x = 0) or the flat-plate leading edge [m]."),
        l_down: num("Outlet length downstream", "Domain", "m", 0.381)
            .when("shape", STEP)
            .help("Channel length downstream of the step from x = 0 to the outlet [m]."),
        n_step: int("Cells across the step", "Domain", 15)
            .when("shape", STEP)
            .help("Mesh density: the other directions scale with it (15: about 3 200 cells, 30: about 12 700)."),
        mesh_h: num("Mesh size", "Domain", "m", 0.01)
            .when("shape", GEOM)
            .help("Target triangle edge length of the geometry mesh."),
        depth: num("Out-of-plane depth", "Domain", "m", 1.0)
            .help("Thickness in z: flows, forces and heat flows are per depth × depth."),
        rho: num("Density ρ", "Fluid", "kg/m³", 1.2),
        mu: num("Dynamic viscosity μ", "Fluid", "Pa·s", 1.8e-5)
            .help("Fluid dynamic viscosity μ [Pa·s]. Sets kinematic viscosity ν = μ/ρ and the flow Reynolds number."),
        cp: num("Specific heat c_p", "Fluid", "J/(kg·K)", 1006.0)
            .when("energy", TRUE)
            .help("Constant-pressure specific heat capacity of the fluid for the energy equation [J/(kg·K)]."),
        k_th: num("Thermal conductivity k", "Fluid", "W/(m·K)", 0.026)
            .when("energy", TRUE)
            .help("Fluid molecular thermal conductivity k for heat diffusion in the energy equation [W/(m·K)]."),
        beta: num("Thermal expansion coefficient β", "Fluid", "1/K", 3.4e-3)
            .when("energy", TRUE)
            .when("boussinesq", TRUE)
            .help("Volumetric thermal expansion coefficient β in the Boussinesq buoyancy source −β(T − T_ref)g [1/K] (≈ 1/T_ref for an ideal gas)."),
        turbulence: choice("Turbulence model", "Model", TURB, "Laminar")
            .help("Laminar; Menter's k-ω SST (2003); GEKO, the generalised k-ω model with tunable coefficients (defaults close to SST); \
             or the SSG/LRR-ω Reynolds-stress model (six stress equations: anisotropy, curvature and secondary flows)."),
        geko_csep: num("GEKO C_SEP (separation)", "Model", "-", 1.75)
            .when("turbulence", GEKO)
            .help("0.7 … 2.5: larger values separate earlier in adverse pressure gradients."),
        geko_cnw: num("GEKO C_NW (near wall)", "Model", "-", 0.5)
            .when("turbulence", GEKO)
            .help("−2.0 … 2.0: larger values raise wall shear and heat transfer in non-equilibrium flows."),
        geko_cmix: num("GEKO C_MIX (mixing layers)", "Model", "-", 0.3)
            .when("turbulence", GEKO)
            .help("0.0 … 1.0: spreading of free shear layers. Default 0.3 matches the coupled correlation \
             C_MIX,cor(C_SEP) = 0.35·sign(C_SEP − 1)·√|C_SEP − 1| ≈ 0.30 at C_SEP = 1.75; raise C_MIX together with C_SEP \
             to maintain mixing-layer spreading."),
        geko_cjet: num("GEKO C_JET (jets)", "Model", "-", 0.9)
            .when("turbulence", GEKO)
            .help("0.0 … 1.0: jet sub-model of the free-shear-layer term: larger values reduce the spreading rate of jets while keeping \
             that of mixing layers."),
        geko_ccorner: num("GEKO C_CORNER (corner flow / QCR)", "Model", "-", 1.0)
            .when("turbulence", GEKO)
            .help("0.0 … 1.5: scales Spalart (2000) QCR2000 quadratic Reynolds stress C_cr1 = 0.3·C_CORNER for normal-stress \
             anisotropy and corner secondary flows (0 disables QCR; 1 is standard QCR2000)."),
        geko_ccurv: num("GEKO C_CURV (curvature / rotation)", "Model", "-", 1.0)
            .when("turbulence", GEKO)
            .help("0.0 … 1.5: scales Smirnov & Menter (2009) Spalart–Shur streamline curvature / rotation factor on k and ω \
             production (0 disables curvature correction; 1 is standard SST-RC sensitivity)."),
        transition: boolean("Laminar-turbulent transition (γ model)", "Model", false)
            .when("turbulence", TWO_EQ)
            .help("Menter's one-equation intermittency model (2015): onset from the local free-stream turbulence and pressure gradient. \
             Needs a wall-resolving mesh (first-cell y⁺ ≲ 1, Low-Re wall treatment) and a realistic inlet turbulence intensity and length scale."),
        hybrid: choice("Scale resolution", "Model", HYBRID, "RANS")
            .when("turbulence", TWO_EQ)
            .when("@study", TRANSIENT)
            .help("DDES shielding: RANS in the shielded boundary layers, LES with the subgrid model below elsewhere (ν_t = f_s ν_RANS + (1 − f_s) ν_LES). \
             Needs a fine mesh, a time step with a Courant number below about 1 and central convection; a 2D model only resolves 2D eddies."),
        sgs: choice("LES subgrid model", "Model", SGS, "WALE")
            .when("turbulence", TWO_EQ)
            .when("@study", TRANSIENT)
            .when("hybrid", DDES)
            .help("Subgrid-scale eddy viscosity used in the LES region outside DDES-shielded boundary layers: WALE (vanishes automatically at walls) or standard Smagorinsky."),
        wall_treat: choice("Wall treatment", "Model", WALL_TREAT, "Automatic (wall functions)")
            .when("turbulence", TURBULENT)
            .help("Automatic: blends the viscous-sublayer and log-law ω, wall viscosity from Reichardt's law of the wall and log-law production weighted in smoothly above y⁺ ≈ 11, valid for any first-cell y⁺. \
             Low-Re: integrates to the wall (first-cell y⁺ ≲ 1)."),
        energy: boolean("Energy equation (temperature)", "Model", false)
            .help("Solves the scalar temperature transport equation with convection, molecular/turbulent thermal diffusion, and optional buoyancy or radiation."),
        boussinesq: boolean("Buoyancy (Boussinesq)", "Model", false)
            .when("energy", TRUE)
            .help("Momentum source −β (T − T_ref) g."),
        t_ref: num("Reference temperature", "Model", "K", 293.15)
            .when("energy", TRUE)
            .when("boussinesq", TRUE)
            .help("Reference temperature T_ref at which the Boussinesq buoyancy force −β(T − T_ref)g is zero [K]."),
        gravity: vec3("Gravity (model plane)", "Model", "m/s²", [0.0, -9.81, 0.0])
            .when("energy", TRUE)
            .when("boussinesq", TRUE)
            .help("Gravity in the x-y plane of the 2D model (independent of the study gravity, which points along −z for 3D models)."),
        radiation: choice("Radiation", "Model", RADIATION, "None")
            .when("energy", TRUE)
            .help("Discrete ordinates: radiative transfer through a gray absorbing, emitting and isotropically scattering medium, coupled to the energy \
             equation by the source −∇·q_r (temperatures are absolute, in K). Fixed-temperature walls are diffuse gray at the wall temperature; \
             adiabatic and heat-flux walls re-radiate what they absorb (zero net radiative flux, the thermal condition stays the total wall heat \
             flux); inlets and outlets are openings to black surroundings at the inlet / outlet temperature; symmetry planes reflect."),
        rad_quad: choice("Angular quadrature", "Model", RAD_QUAD, "S6")
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help("Level-symmetric S_N: 12 (S4), 24 (S6) or 40 (S8) directions in 2D. Higher orders reduce the ray effect of small hot surfaces and narrow openings."),
        rad_kappa: num("Absorption coefficient κ", "Model", "1/m", 1.0)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help("Gray absorption coefficient of the medium: about 0 for dry air, 0.1 … 1 for combustion gases (path length and composition), more for sooty flames."),
        rad_sigma_s: num("Scattering coefficient σ_s", "Model", "1/m", 0.0)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help("Isotropic scattering by particles or droplets."),
        rad_interval: int("Radiation update interval", "Model", 10)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help("Static study: flow iterations per radiation solve. Transient study: time steps per radiation solve (1 unless the temperature changes slowly)."),
        u_in: num("Inlet mean velocity", "Boundary conditions", "m/s", 1.0)
            .when("shape", WITH_INLET)
            .help("Inlet bulk (or free-stream for power-law) speed normal to the inlet patch [m/s]. A wired CFD Gas Inlet with a mass flow ṁ replaces it by ṁ / (ρ A) (A: inlet area, patch length × depth), unless this attribute is driven by a case parameter."),
        profile: choice("Inlet profile", "Boundary conditions", PROFILES, "Uniform")
            .when("shape", WITH_INLET)
            .help("Profile across the inlet with the given mean (power law: maximum) velocity."),
        delta_in: num("Inlet boundary-layer thickness", "Boundary conditions", "m", 0.019)
            .when("shape", WITH_INLET)
            .when("profile", POWER_LAW)
            .help("Thickness δ of the incoming 1/7-power-law turbulent boundary layer on the walls of the inlet patch [m]."),
        tu: num("Inlet turbulence intensity", "Boundary conditions", "-", 0.02)
            .when("turbulence", TURBULENT)
            .help("k = 1.5 (I U)²."),
        l_turb: num("Inlet turbulence length scale", "Boundary conditions", "m", 0.001)
            .when("turbulence", TURBULENT)
            .help("ω = √k / (C_μ^¼ ℓ)."),
        p_out: num("Outlet static pressure", "Boundary conditions", "Pa", 0.0)
            .when("shape", WITH_INLET)
            .help("Fixed gauge static pressure prescribed at pressure-outlet patches [Pa]."),
        u_wall: vec3("Moving wall velocity", "Boundary conditions", "m/s", [1.0, 0.0, 0.0])
            .when("shape", WITH_MOVING)
            .help("Velocity of the cavity lid / of the 'Moving wall' sides (tangential part used)."),
        t_in: num("Inlet / initial temperature", "Boundary conditions", "K", 293.15)
            .when("energy", TRUE)
            .help("Temperature of fluid entering inlet patches and initial uniform domain temperature [K]. A wired CFD Gas Inlet with a temperature, or a wired CFD Fluid Domain with a changed fluid temperature T0, replaces it (the inlet wins), unless this attribute is driven by a case parameter."),
        wall_thermal: choice("Wall thermal condition", "Boundary conditions", WALL_THERMAL, "Adiabatic")
            .when("energy", TRUE)
            .help("Thermal boundary condition applied on solid walls: Adiabatic (zero heat flux), Fixed temperature, or prescribed Heat flux into the fluid."),
        t_wall: num("Wall temperature", "Boundary conditions", "K", 323.15)
            .when("energy", TRUE)
            .when("wall_thermal", FIXED_TEMP)
            .help("Prescribed isothermal wall temperature [K] (used when no thermal boundary is wired to 'thermal'; a wired Fixed Temperature / Convection boundary always takes precedence)."),
        q_wall_mode: choice("Wall heat input", "Boundary conditions", HEAT_SPEC, "Flux density (W/m²)")
            .when("energy", TRUE)
            .when("wall_thermal", HEAT_FLUX)
            .help("Whether 'q_wall' (and a wired Heat Flow Source `th_heat_source`) specifies uniform wall heat flux density q'' [W/m²] or total wall power P [W] divided uniformly across the total wall area A_wall [m²]. A wired `heat_flux_bc` is always read as flux density [W/m²]."),
        q_wall: num("Wall heat flux / power into the fluid", "Boundary conditions", "W/m² or W", 100.0)
            .when("energy", TRUE)
            .when("wall_thermal", HEAT_FLUX)
            .help("Prescribed wall heat flux density [W/m²] or total wall power [W] entering the fluid according to 'Wall heat input' (positive heats the fluid; a wired thermal boundary on 'thermal' always takes precedence)."),
        rad_eps: num("Wall emissivity ε", "Boundary conditions", "-", 0.8)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help("Emissivity of fixed-temperature walls, in (0, 1] (Geometry: of every side without its own emissivity below). Adiabatic and heat-flux \
             walls re-radiate everything they absorb, whatever their emissivity."),
        bc_left: choice("Left side (x min)", "Boundary conditions", SIDE_BC, "Velocity inlet")
            .when("shape", GEOM)
            .help(SIDE_BC_HELP),
        bc_right: choice("Right side (x max)", "Boundary conditions", SIDE_BC, "Pressure outlet")
            .when("shape", GEOM)
            .help(SIDE_BC_HELP),
        bc_bottom: choice("Bottom side (y min)", "Boundary conditions", SIDE_BC, "Wall")
            .when("shape", GEOM)
            .help(SIDE_BC_HELP),
        bc_top: choice("Top side (y max)", "Boundary conditions", SIDE_BC, "Wall")
            .when("shape", GEOM)
            .help(SIDE_BC_HELP),
        bc_other: choice("Other edges (holes, curves)", "Boundary conditions", SIDE_BC, "Wall")
            .when("shape", GEOM)
            .help(SIDE_BC_HELP),
        rad_eps_left: num("Emissivity, left side", "Boundary conditions", "-", -1.0)
            .when("shape", GEOM)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help(RAD_EPS_SIDE_HELP),
        rad_eps_right: num("Emissivity, right side", "Boundary conditions", "-", -1.0)
            .when("shape", GEOM)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help(RAD_EPS_SIDE_HELP),
        rad_eps_bottom: num("Emissivity, bottom side", "Boundary conditions", "-", -1.0)
            .when("shape", GEOM)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help(RAD_EPS_SIDE_HELP),
        rad_eps_top: num("Emissivity, top side", "Boundary conditions", "-", -1.0)
            .when("shape", GEOM)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help(RAD_EPS_SIDE_HELP),
        rad_eps_other: num("Emissivity, other edges", "Boundary conditions", "-", -1.0)
            .when("shape", GEOM)
            .when("energy", TRUE)
            .when("radiation", RAD_ON)
            .help(RAD_EPS_SIDE_HELP),
    }
}

impl FvmFlow2dCoreParams {
    /// Returns the configured boundary-condition choice for a bound-geometry side patch.
    pub fn side_bc(&self, side: &str) -> &str {
        match side {
            "left" => &self.bc_left,
            "right" => &self.bc_right,
            "bottom" => &self.bc_bottom,
            "top" => &self.bc_top,
            _ => &self.bc_other,
        }
    }

    /// Returns the per-side emissivity override for a bound-geometry side patch.
    pub fn rad_eps_side(&self, side: &str) -> Option<f64> {
        match side {
            "left" => Some(self.rad_eps_left),
            "right" => Some(self.rad_eps_right),
            "bottom" => Some(self.rad_eps_bottom),
            "top" => Some(self.rad_eps_top),
            "other" => Some(self.rad_eps_other),
            _ => None,
        }
    }
}

crate::define_params! {
    /// Solver and output parameters of `fvm_flow_2d`.
    pub struct FvmFlow2dSolverParams {
        algorithm: choice("Pressure-velocity coupling (steady)", "Solver", ALGORITHMS, "SIMPLEC")
            .help("Static study. The Transient study uses PISO."),
        scheme: choice("Convection scheme", "Solver", SCHEMES, "Linear upwind (2nd order)")
            .help("Momentum and temperature; k and ω use upwind."),
        alpha_u: num("Velocity under-relaxation", "Solver", "-", 0.7)
            .help("Static study. 0.7 is robust on any mesh; 0.9 converges about three times faster on quadrilaterals."),
        alpha_p: num("Pressure under-relaxation (SIMPLE)", "Solver", "-", 0.3)
            .when("algorithm", SIMPLE_ALG)
            .help("Under-relaxation factor for the pressure correction in steady SIMPLE, in [0.01, 1] [-]. Lower values stabilize difficult flows at the cost of slower convergence."),
        max_iter: int("Maximum iterations (steady)", "Solver", 3000)
            .help("Upper limit on steady SIMPLE/SIMPLEC outer iterations if the residual tolerance is not reached earlier."),
        tol: num("Residual tolerance (steady)", "Solver", "-", 1e-6)
            .help("Iterations stop when all normalised residuals are below it."),
        n_nonorth: int("Non-orthogonal correctors", "Solver", 0)
            .help("Extra pressure corrections on skewed meshes (one is added automatically above 5° non-orthogonality)."),
        p_solver: choice("Pressure solver", "Solver", P_SOLVERS, "Auto")
            .help("Auto: direct sparse Cholesky/LU up to 15,000 cells, CG + AMG above. DIC-PCG: iterative baseline. CG + AMG: large meshes. Direct: exact, for small/medium meshes."),
        time_scheme: choice("Time scheme", "Solver", TIME_SCHEMES, "BDF2 (2nd order)")
            .when("@study", TRANSIENT)
            .help("Implicit time-integration scheme for transient PISO: 2nd-order BDF2 (recommended for time accuracy) or 1st-order backward Euler (more dissipative)."),
        n_corr: int("PISO correctors (minimum)", "Solver", 2)
            .when("@study", TRANSIENT)
            .help("More are added (up to 20) until the continuity error is below 1e-6."),
        init_rest: boolean("Start from rest", "Solver", false)
            .help("Initial velocity zero (else the inlet velocity everywhere)."),
        probe: vec3("Probe point", "Output", "m", [1.0, 0.05, 0.0])
            .help("Point whose velocity, pressure (and temperature) are recorded (x, y). A wired CFD Flow Probe (point mode; the first one when several are wired) replaces it with its position, unless this attribute is driven by a case parameter."),
        profile_x: num("Profile station x", "Output", "m", 1.0)
            .help("x of the velocity profile curve u(y)."),
        store_fields: boolean("Store fields", "Output", true)
            .help("Velocity, pressure, turbulence and temperature fields for the Fields view."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `fvm_twofluid_2d`.
    pub struct FvmTwoFluid2dParams {
        shape: choice("Geometry", "Domain", TF_SHAPES, "Bubble column")
            .help("Bubble column: vertical rectangle of width W and height H (y up), both phases enter at the bottom, pressure outlet at the top. \
             Heated tube (area-averaged): one column of cells along the axis of a vertical tube of diameter D and heated length L (a 1D two-fluid \
             model); the wall heat flux enters each cell through the wetted perimeter."),
        width: num("Width W", "Domain", "m", 0.1)
            .when("shape", TF_COLUMN)
            .help("Horizontal width W of the 2D vertical bubble column (hydraulic diameter D_h = 2W) [m]."),
        height: num("Height H", "Domain", "m", 1.0)
            .when("shape", TF_COLUMN)
            .help("Vertical height H of the bubble column from the bottom inlet to the top pressure outlet [m]."),
        nx: int("Cells across", "Domain", 2)
            .when("shape", TF_COLUMN)
            .help("Number of finite-volume cells across the column width W."),
        ny: int("Cells along the height", "Domain", 40)
            .when("shape", TF_COLUMN)
            .help("Number of finite-volume cells along the vertical column height H."),
        depth: num("Out-of-plane depth", "Domain", "m", 0.1)
            .when("shape", TF_COLUMN)
            .help("Flows are per depth × depth."),
        tube_d: num("Tube diameter D", "Domain", "m", 0.0154)
            .when("shape", TF_TUBE)
            .help("Inner diameter D of the vertical heated tube; sets wetted perimeter-to-area ratio 4/D and hydraulic diameter [m]."),
        tube_l: num("Heated length L", "Domain", "m", 2.0)
            .when("shape", TF_TUBE)
            .help("Vertical heated length L of the 1D area-averaged boiling tube [m]."),
        n_axial: int("Cells along the tube", "Domain", 100)
            .when("shape", TF_TUBE)
            .help("Number of axial finite-volume cells along the heated tube length L (at least 4)."),
        rho_c: num("Liquid density ρ_c", "Phases", "kg/m³", 998.0)
            .help("Constant mass density of the continuous liquid phase [kg/m³]."),
        mu_c: num("Liquid viscosity μ_c", "Phases", "Pa·s", 1.0e-3)
            .help("Dynamic viscosity of the continuous liquid phase, used in viscous stresses, drag Reynolds number, and Prandtl number [Pa·s]."),
        rho_d: num("Dispersed-phase density ρ_d", "Phases", "kg/m³", 1.2)
            .help("Boiling: the saturated vapour density."),
        mu_d: num("Dispersed-phase viscosity μ_d", "Phases", "Pa·s", 1.8e-5)
            .help("Dynamic viscosity of the dispersed phase (bubbles, droplets, or particles) [Pa·s]."),
        d_b: num("Dispersed-phase diameter d", "Phases", "m", 2e-3)
            .help("Bubble / drop / particle diameter (boiling with the subcooling model: not used)."),
        drag: choice("Drag law", "Phases", TF_DRAGS, "Schiller-Naumann")
            .help("Schiller-Naumann: C_D = 24/Re (1 + 0.15 Re^0.687), 0.44 above Re = 1000; interfacial area 6 α_d α_c / d. Stokes: C_D = 24/Re."),
        gravity: vec3("Gravity (model plane)", "Phases", "m/s²", [0.0, -9.81, 0.0])
            .help("Along the column / tube axis (y) for both geometries."),
        j_c: num("Liquid superficial velocity j_c", "Boundary conditions", "m/s", 0.1)
            .when("shape", TF_COLUMN)
            .help("Inlet volume flow of the liquid per inlet area [m/s]. A wired CFD Gas Inlet with a mass flow ṁ of the liquid replaces it by ṁ / (ρ_c A), unless this attribute is driven by a case parameter."),
        j_d: num("Dispersed superficial velocity j_d", "Boundary conditions", "m/s", 0.02)
            .when("shape", TF_COLUMN)
            .help("Inlet volumetric flux of the dispersed phase per unit total inlet area (phase velocity is j_d / α_in) [m/s]."),
        alpha_in: num("Inlet dispersed volume fraction", "Boundary conditions", "-", 0.1)
            .when("shape", TF_COLUMN)
            .help("The inlet phase velocities are j_d/α and j_c/(1 − α)."),
        g_mass: num("Mass flux G", "Boundary conditions", "kg/(m²·s)", 900.0)
            .when("shape", TF_TUBE)
            .help("Liquid enters at G/ρ_c, without vapour. A wired CFD Gas Inlet with a mass flow ṁ replaces G by ṁ / A (A: inlet area), unless this attribute is driven by a case parameter."),
        side: choice("Side walls", "Boundary conditions", TF_SIDES, "Free slip")
            .when("shape", TF_COLUMN)
            .help("Momentum boundary condition on the vertical column walls: Free slip (symmetry) or No slip for liquid with free slip for bubbles."),
        p_out: num("Outlet pressure", "Boundary conditions", "Pa", 0.0)
            .help("Fixed static pressure prescribed at the top outlet boundary [Pa]."),
        boiling: boolean("Subcooled boiling (energy equation)", "Boiling (RPI wall boiling)", false)
            .help("Liquid energy equation with the vapour at saturation, RPI wall boiling on the heated walls (Kurul-Podowski: Tolubinsky-Kostanchuk \
             departure diameter, Cole frequency, Lemmert-Chawla site density, Del Valle-Kenning area of influence) and Ranz-Marshall bulk \
             condensation. The dispersed phase is the vapour: its density must be the saturated vapour density."),
        heated: choice("Heated side walls", "Boiling (RPI wall boiling)", TF_HEATED, "Both")
            .when("shape", TF_COLUMN)
            .when("boiling", TRUE)
            .help("Selects which vertical walls of the bubble column receive the prescribed wall heat flux q_wall for RPI boiling."),
        t_sat: num("Saturation temperature", "Boiling (RPI wall boiling)", "K", 373.12)
            .when("boiling", TRUE)
            .help("Liquid-vapour saturation temperature T_sat at the operating pressure (vapour is held at T_sat) [K]."),
        h_lv: num("Latent heat h_lv", "Boiling (RPI wall boiling)", "J/kg", 2.257e6)
            .when("boiling", TRUE)
            .help("Latent heat of vaporization h_lv used in RPI evaporation rate and Ranz-Marshall bulk condensation [J/kg]."),
        cp_l: num("Liquid specific heat c_p", "Boiling (RPI wall boiling)", "J/(kg·K)", 4216.0)
            .when("boiling", TRUE)
            .help("Constant c_p: for large subcoolings choose (h_f − h_in)/(T_sat − T_in), so that saturation is reached where the enthalpy reaches h_f."),
        k_l: num("Liquid conductivity k_l", "Boiling (RPI wall boiling)", "W/(m·K)", 0.68)
            .when("boiling", TRUE)
            .help("Liquid thermal conductivity k_l used in energy diffusion, Dittus-Boelter h_c, RPI quenching, and Ranz-Marshall Nusselt number [W/(m·K)]."),
        t_in: num("Inlet / initial liquid temperature", "Boiling (RPI wall boiling)", "K", 363.15)
            .when("boiling", TRUE)
            .help("Temperature of subcooled liquid entering at the bottom inlet and initial uniform liquid temperature [K]. A wired CFD Gas Inlet with a temperature replaces it, unless this attribute is driven by a case parameter."),
        q_wall: num("Wall heat flux", "Boiling (RPI wall boiling)", "W/m²", 1.0e5)
            .when("boiling", TRUE)
            .help("Uniform heat flux applied to the heated tube perimeter or selected column side walls, partitioned by the RPI model [W/m²]."),
        h_c: num("Single-phase heat transfer coefficient", "Boiling (RPI wall boiling)", "W/(m²·K)", 0.0)
            .when("boiling", TRUE)
            .help("Liquid convection coefficient of the RPI partition. 0: Dittus-Boelter, 0.023 Re^0.8 Pr^0.4 k/D_h with the liquid inlet flow \
             (D_h = D for the tube, 2W for the column)."),
        bubble: choice("Bubble diameter", "Boiling (RPI wall boiling)", TF_BUBBLE, "From the subcooling (Kurul-Podowski)")
            .when("boiling", TRUE)
            .help("Bubble diameter closure for drag and condensation: fixed diameter d_b, or linear Kurul-Podowski interpolation with local liquid subcooling."),
        d_min: num("Bubble diameter at 13.5 K subcooling", "Boiling (RPI wall boiling)", "m", 1.5e-4)
            .when("bubble", TF_SUBCOOL)
            .help("Minimum bulk bubble diameter in the Kurul-Podowski subcooling correlation, reached at ΔT_sub ≥ 13.5 K [m]."),
        d_max: num("Bubble diameter at saturation", "Boiling (RPI wall boiling)", "m", 1.0e-3)
            .when("bubble", TF_SUBCOOL)
            .help("Maximum bulk bubble diameter in the Kurul-Podowski correlation at zero liquid subcooling (T_l ≥ T_sat) [m]."),
        condensation: boolean("Bulk condensation (Ranz-Marshall)", "Boiling (RPI wall boiling)", true)
            .when("boiling", TRUE)
            .help("Enables interfacial condensation of saturated vapour bubbles into subcooled bulk liquid using the Ranz-Marshall Nusselt correlation."),
        rpi_d_ref: num("RPI departure diameter reference", "Boiling (RPI wall boiling)", "m", 0.6e-3)
            .when("boiling", TRUE)
            .help("Tolubinsky-Kostanchuk d_w = d_ref exp(−ΔT_sub/ΔT_ref) ≤ d_max."),
        rpi_dt_ref: num("RPI departure reference subcooling", "Boiling (RPI wall boiling)", "K", 45.0)
            .when("boiling", TRUE)
            .help("Reference subcooling scale ΔT_ref in the Tolubinsky-Kostanchuk bubble departure diameter correlation [K]."),
        rpi_dw_max: num("RPI maximum departure diameter", "Boiling (RPI wall boiling)", "m", 1.4e-3)
            .when("boiling", TRUE)
            .help("Upper cap d_max on the Tolubinsky-Kostanchuk bubble departure diameter d_w [m]."),
        rpi_lc_m: num("Lemmert-Chawla factor m", "Boiling (RPI wall boiling)", "1/(m·K)", 210.0)
            .when("boiling", TRUE)
            .help("Site density N_w = (m ΔT_sup)^n [1/m²]."),
        rpi_lc_n: num("Lemmert-Chawla exponent n", "Boiling (RPI wall boiling)", "-", 1.805)
            .when("boiling", TRUE)
            .help("Exponent n in the Lemmert-Chawla active nucleation site density correlation N_w = (m ΔT_sup)^n [-]."),
        rpi_wait: num("RPI waiting time factor", "Boiling (RPI wall boiling)", "-", 0.8)
            .when("boiling", TRUE)
            .help("Waiting time t_w = factor / f."),
        alpha_res: num("Residual volume fraction", "Solver", "-", 1e-6)
            .help("Minimum phase volume-fraction threshold below which phase momentum diagonal regularization prevents division by zero, in [1e-12, 1e-2] [-]."),
        n_outer: int("Outer iterations per step", "Solver", 1)
            .help("Number of phase-coupled SIMPLE outer iterations performed per time step (clamped to [1, 20]; increase for tighter pressure-velocity-void coupling)."),
        upwind: boolean("First-order upwind convection", "Solver", true)
            .help("Off: linear upwind (2nd order) for the momentum and energy equations."),
    }
}

crate::define_params! {
    /// Passive scalar transport (e.g. local mean age of fluid) parameters of `fvm_flow_2d`.
    pub struct FvmFlow2dPassiveScalarParams {
        passive_scalar: boolean("Passive scalar transport (age of air)", "Passive scalar", false)
            .help("Solves ∂φ/∂t + ∇·(u φ) = ∇·((D + ν_t/Sc_t) ∇φ) + S with φ = φ_in on inlets and zero gradient on walls, outlets, and symmetry planes. Set S = 1 and φ_in = 0 for local mean age of fluid (τ_out = V/Q)."),
        scalar_diff: num("Molecular diffusivity D", "Passive scalar", "m²/s", 2.0e-5)
            .when("passive_scalar", TRUE)
            .help("Molecular diffusivity D of the passive scalar [m²/s]. Set to 0 for pure advective residence-time transport."),
        scalar_sc_t: num("Turbulent Schmidt number Sc_t", "Passive scalar", "-", 0.7)
            .when("passive_scalar", TRUE)
            .help("Turbulent Schmidt number Sc_t in the effective diffusivity D + ν_t / Sc_t [-]."),
        scalar_source: num("Volumetric source S", "Passive scalar", "unit/s", 1.0)
            .when("passive_scalar", TRUE)
            .help("Constant volumetric source S per unit volume [unit/s] (1.0 for local mean age of fluid [s])."),
        scalar_inlet: num("Inlet scalar value φ_in", "Passive scalar", "unit", 0.0)
            .when("passive_scalar", TRUE)
            .help("Dirichlet scalar value imposed on all velocity-inlet patches (0.0 for local mean age of fluid)."),
    }
}
