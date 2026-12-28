//! Library definitions of the computational fluid dynamics components (`cfd_*`, `omp-lbm`).

use super::params::{
    CfdBodyParams, CfdDomainParams, CfdInletParams, CfdLiquidParams, CfdParticlesParams, CfdProbeParams, CfdRotorParams,
};
use crate::comp_def::{Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side, interface};

/// Whether `kind` is a CFD component.
pub fn is_cfd(kind: &str) -> bool {
    kind.starts_with("cfd_")
}

pub const DIMS: &[&str] = &["2D (D2Q9, x–y plane)", "3D (D3Q19)", "3D (D3Q27)"];

/// Whether a `cfd_domain` `"dim"` choice is 3D (`D3Q19` or `D3Q27`).
pub fn is_dim3(dim: &str) -> bool {
    dim == DIMS[1] || dim == DIMS[2]
}
pub const FLUIDS: &[&str] = &["Air (20 °C, 1 atm)", "Water (20 °C)", "Custom"];
/// Compressibility regime selection for `cfd_domain`.
pub const COMPRESSIBILITY_MODES: &[&str] = &[
    "Automatic (from Mach number)",
    "Incompressible (low Mach < 0.3)",
    "Compressible ideal gas (transonic / supersonic / hypersonic)",
];

/// Whether `compressibility` selects automatic Mach-regime switching.
pub fn compressibility_is_auto(mode: &str) -> bool {
    mode.is_empty() || mode == COMPRESSIBILITY_MODES[0]
}

/// Whether `compressibility` explicitly forces the incompressible low-Mach solver.
pub fn compressibility_is_forced_incomp(mode: &str) -> bool {
    mode == COMPRESSIBILITY_MODES[1]
}

/// Whether `compressibility` explicitly forces the compressible ideal-gas solver.
pub fn compressibility_is_forced_comp(mode: &str) -> bool {
    mode == COMPRESSIBILITY_MODES[2]
}
pub const BCS: &[&str] = &[
    "Far field (free stream)",
    "Periodic",
    "No-slip walls",
    "Parabolic inlet / pressure outlet",
    "Free-slip walls",
];
/// Inlet velocity profile for `cfd_domain` on the `x−` face (`ABL_INLET`).
pub const ABL_MODES: &[&str] = &["Uniform", "Log-law ABL", "Power-law ABL"];
/// Choices of the removed attribute 'slice' (old models and example builders still name them; the result view chooses planes now).
pub const SLICES: &[&str] = &["z (x–y plane)", "y (x–z plane)", "x (y–z plane)"];
/// Source of a `cfd_body`'s geometry.
pub const BODY_SOURCES: &[&str] = &["Wired body", "Geometry asset", "Porous / fan blockage"];
/// Rheology model of a `cfd_domain`.
pub const RHEOLOGIES: &[&str] = &["Newtonian", "Carreau-Yasuda"];
/// Operating mode of a `cfd_inlet`.
pub const INLET_MODES: &[&str] = &["Gas jet", "Wave maker (regular / JONSWAP)"];
/// Legacy shape choices of a `cfd_body` without a bound geometry.
pub const SHAPES: &[&str] = &[
    "Shape of the wired body",
    "Box / rectangle",
    "Sphere / circle",
    "Cylinder",
    "Wing / airfoil (NACA 4-digit)",
    "STL file",
    "Polygon (2D)",
];
pub const HEAT_MODES: &[&str] =
    &["Adiabatic", "Forced convection correlation (local flow speed)", "Resolved (LBM temperature field)"];
pub const SENSES: &[&str] = &["Counter-clockwise about the thrust axis", "Clockwise about the thrust axis"];
pub const ROTOR_MODELS: &[&str] = &[
    "Actuator disk (blade element theory)",
    "Resolved blades (re-voxelized mesh)",
    "Resolved blades (immersed boundary, element-wise loads)",
];
pub const PRECISIONS: &[&str] = &["Automatic (FP32 in 2D, FP16S in 3D)", "FP32", "FP16S"];
pub const LIQUID: &str = "cfd_liquid";
pub const PARTICLES: &str = "cfd_particles";
pub const LIQUID_SOURCES: &[&str] = &["Box / rectangle", "Sphere / circle", "Geometry asset"];
pub const PARTICLE_MODES: &[&str] = &[
    "Passive tracers (one-way)",
    "Two-way coupled (Schiller–Naumann drag)",
    "Droplets (one-way parcels: evaporation, erosion)",
];
/// Droplet temperature model of the parcels of a `cfd_particles` set.
pub const EVAP_MODES: &[&str] = &["Off", "Isothermal droplet (d²-law)", "Lumped droplet temperature (wet bulb)"];
/// Wall erosion model of the parcels of a `cfd_particles` set.
pub const EROSION_MODES: &[&str] = &["Off", "Finnie (ductile metal)"];
/// Operating mode of a `cfd_probe`.
pub const PROBE_MODES: &[&str] = &["Point probe", "FW-H surface (far-field noise)"];
/// Clausius–Mossotti model selection for `cfd_particles` dielectrophoresis.
pub const DEP_CM_MODES: &[&str] = &["Direct Re[f_CM]", "Clausius–Mossotti from ε_r, σ, f"];
pub const PARTICLE_REGIONS: &[&str] = &["Box / rectangle", "Point / single particle", "Geometry asset"];
/// Kind of the hot-gas inlet: an opening in a face of a CFD domain fed by the gas network (or by its own attributes).
pub const INLET: &str = "cfd_inlet";
/// Faces of a domain box an inlet can sit on (the opening is cut into the face; best a no-slip wall).
pub const FACES: &[&str] = &[
    "x− face (lower x)",
    "x+ face (upper x)",
    "y− face (lower y)",
    "y+ face (upper y)",
    "z− face (lower z, 3D)",
    "z+ face (upper z, 3D)",
];
pub const OPENINGS: &[&str] = &["Rectangle", "Circle"];

/// Whether the gas interface of inlet `id` is wired (then the gas network feeds it).
pub fn inlet_gas_wired(p: &crate::model::Project, id: u32) -> bool {
    p.connections
        .iter()
        .any(|k| (k.a.comp == id && k.a.interface == "gas") || (k.b.comp == id && k.b.interface == "gas"))
}

/// Whether the liquid interface of inlet `id` is wired (then a hydraulic network feeds it).
pub fn inlet_liquid_wired(p: &crate::model::Project, id: u32) -> bool {
    p.connections
        .iter()
        .any(|k| (k.a.comp == id && k.a.interface == "liquid") || (k.b.comp == id && k.b.interface == "liquid"))
}

/// Connected peer component ID wired to `(comp_id, iface_name)`, if any.
pub fn wired_peer_comp(p: &crate::model::Project, comp_id: u32, iface_name: &str) -> Option<u32> {
    p.connections.iter().find_map(|k| {
        if k.a.comp == comp_id && k.a.interface == iface_name {
            Some(k.b.comp)
        } else if k.b.comp == comp_id && k.b.interface == iface_name {
            Some(k.a.comp)
        } else {
            None
        }
    })
}

/// Fluid–structure coupling of an immersed body.
pub const COUPLINGS: &[&str] =
    &["Simplified (voxelized rigid shape, resultant force and torque)", "Detailed (element-wise immersed boundary)"];
/// Coupling choice of a domain for all its objects.
pub const FSI_MODES: &[&str] =
    &["Per object (the setting of each body and rotor)", "Simplified for every object", "Detailed for every object"];

/// Whether an object uses the detailed coupling: the domain's choice (`fsi`, one of [`FSI_MODES`]) or its own (`own`).
pub fn detailed(fsi: &str, own: bool) -> bool {
    if fsi == FSI_MODES[1] {
        false
    } else if fsi == FSI_MODES[2] {
        true
    } else {
        own
    }
}

/// Wall treatment of a voxelized object (`cfd_body`, resolved-blade `cfd_rotor`): follows the domain's 'Precise walls',
/// or overrides it for this object.
pub const WALL_MODES: &[&str] = &["Domain setting", "Precise (interpolated)", "Voxel staircase"];

/// Whether a voxelized object gets interpolated (curved-wall) bounce-back: the domain switch (`precise_walls`) must be on
/// (off forces every object to the staircase) and the object's own `wall` choice (one of [`WALL_MODES`]) must not be
/// "Voxel staircase"; "Domain setting" means precise.
pub fn precise_wall(domain_on: bool, own: &str) -> bool {
    domain_on && own != WALL_MODES[2]
}

/// Whether an object explicitly asks for precise walls that the domain switch turns off (the run warns).
pub fn precise_wall_vetoed(domain_on: bool, own: &str) -> bool {
    !domain_on && own == WALL_MODES[1]
}

/// Grid refinement of a body, rotor or probe: follows the domain's 'Grid refinement', or overrides it.
pub const REFINE_MODES: &[&str] = &["Domain setting", "Refine", "No refinement"];

/// How the lattice flow probes sample the flow (`PROBEMODE` of `omp-lbm`).
pub const PROBE_SAMPLING: &[&str] = &["Interpolated", "Nearest cell"];
/// Subgrid (Smagorinsky–Lilly) model of the incompressible lattice: by the cell Reynolds number, or forced.
pub const SUBGRID_MODES: &[&str] = &["Automatic", "On", "Off"];

/// (density kg/m³, kinematic viscosity m²/s, conductivity W/(m·K), specific heat J/(kg·K), expansion 1/K) of a preset.
pub fn fluid_props(preset: &str) -> Option<[f64; 5]> {
    match preset {
        "Air (20 °C, 1 atm)" => Some([1.204, 1.516e-5, 0.0257, 1005.0, 3.43e-3]),
        "Water (20 °C)" => Some([998.2, 1.004e-6, 0.598, 4182.0, 2.07e-4]),
        _ => None,
    }
}

fn fp(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Fluid, false, side)
}

/// Primary object of the `omp-lbm` lattice Boltzmann solver that computes the component.
fn cfd_object(kind: &str) -> &'static str {
    match kind {
        "cfd_domain" => {
            "omp-lbm: LBM lattice (D2Q9 / D3Q19 / D3Q27 lattice Boltzmann, SRT incompressible or calorically perfect ideal-gas compressible `comp=1` for transonic / supersonic / hypersonic flow, equilibrium far-field / supersonic outflow boundaries, Smagorinsky–Lilly LES in 3D, optional temperature field or VOF free surface)"
        }
        "cfd_body" => {
            "omp-lbm: moving solid boundary (voxelized mesh, TYPE_S cells with wall velocity; force field summed over the object) or immersed boundary markers (direct forcing, element-wise loads on FE parts)"
        }
        "cfd_rotor" => {
            "omp-lbm: rotating solid boundary (propeller mesh re-voxelized as it turns; thrust and torque from the force field)"
        }
        "cfd_probe" => "omp-lbm: lattice point sample (density, velocity, temperature)",
        "cfd_inlet" => {
            "omp-lbm: mass, heat and species source cells behind an opening (Gas jet), or time-varying Airy / JONSWAP orbital velocity and surface elevation on a free-surface face (Wave maker)"
        }
        LIQUID => "omp-lbm: initial VOF liquid fill region (φ = 1 inside box, sphere/circle or geometry asset)",
        PARTICLES => {
            "omp-lbm: Lagrangian point-particle set (RK2 passive tracers or two-way Schiller–Naumann drag with Peskin force spreading)"
        }
        _ => "omp-lbm: element of the lattice Boltzmann flow domain",
    }
}

fn cc(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    description: &'static str,
    interfaces: Vec<InterfaceDef>,
    params: Vec<ParamDef>,
) -> CompDef {
    CompDef {
        kind,
        name,
        dim: Dim::D3,
        cat: Cat::Cfd,
        also: &[Dim::D2],
        icon,
        chrono: cfd_object(kind),
        description,
        interfaces,
        params,
    }
}

pub fn defs() -> Vec<CompDef> {
    vec![
        cc(
            "cfd_domain",
            "CFD Fluid Domain",
            "▦",
            "Box of fluid simulated with the lattice Boltzmann method (`omp-lbm` on CubeCL wgpu / CUDA devices): 2D (x–y plane) or 3D, with bounds taken from its bound Geometry Asset. Automatically switches between low-Mach incompressible LBM (Ma < 0.3) and compressible calorically perfect ideal-gas LBM (`comp=1`, total energy and Sutherland viscosity) for transonic (0.3 ≤ Ma < 1.2), supersonic (1.2 ≤ Ma < 5.0), and hypersonic (Ma ≥ 5.0) gas flows. Immersed bodies, rotors, hot-gas inlets, liquid regions, particle sets and probes are wired to its objects interface (inlets may also wire directly to projected face/edge interfaces on its Geometry Asset). The free stream U∞(t) enters through far-field faces (each axis has its own face choice: far field, periodic, no-slip walls, a parabolic inlet with a pressure outlet, or free-slip walls, which are symmetry planes: no flow through the face and no shear, for a half domain cut by a symmetry plane or a wide channel; not with free surface, the compressible lattice, particle sets or several devices); with heat transfer on, the fluid carries a temperature field with Boussinesq buoyancy (or a passive temperature without buoyancy), and it can carry the mass fractions of chemical species and burn them (global one-step reactions per cell). Wire a body to 'follow' to move the box with it (a flying vehicle): the far field then sees the body's flight speed. Numerics: voxelized solids get precise (interpolated) walls by default; the option can be switched off. The speed-regime transition is smoothed by default (2D stabilizer near τ = 1/2, regime log and warnings); the option can be switched off.",
            vec![
                interface("objects", Domain::Fluid, true, Side::Bottom),
                interface("follow", Domain::Mech, false, Side::Left),
                interface("mag", Domain::Magnetic, false, Side::Right),
            ],
            CfdDomainParams::param_defs(),
        ),
        cc(
            "cfd_body",
            "CFD Immersed Body",
            "⬬",
            "A solid in the flow: either the shape of the rigid body or flexible FE part wired to 'body' ('Wired body'), or this component's bound Geometry Asset ('Geometry asset', moving with 'body' if wired, or fixed in the domain). Coupling: simplified (the shape is voxelized as a rigid solid; the resultant fluid force and torque act on the body, or are spread over the FE nodes) or detailed (immersed boundary markers on every element of the surface: the deformed shape and its velocities go to the fluid, element-wise fluid loads to the nodes, the surface pressure to the results). Its heat interface exchanges heat with the thermal network: a forced-convection correlation from the local flow speed, or the resolved LBM temperature field. 'Wall' chooses precise (interpolated) or voxel staircase walls for the simplified coupling. 'Sets the speed regime' chooses whether its speed selects the incompressible or compressible solver.",
            vec![
                fp("domain", Side::Top),
                interface("body", Domain::Mech, false, Side::Left),
                interface("heat", Domain::Heat, false, Side::Right),
            ],
            CfdBodyParams::param_defs(),
        ),
        cc(
            "cfd_rotor",
            "CFD Rotor / Propeller",
            "✢",
            "A propeller (or fan) in the 3D flow, with blades of constant geometric pitch and linear chord taper (or an optional custom blade Geometry Asset bound to this component): an actuator disk whose loads come from blade element theory with the inflow the lattice computes at the disk (default; works from ~10 cells across the diameter), or resolved blades re-voxelized as they turn (needs ≥ 100 cells across the diameter). It spins with the shaft wired to 'shaft' (a motor, the power train) and loads it with the aerodynamic torque; thrust, side forces and moments act on the body wired to 'mount'. Without a shaft the speed follows rpm(t). Channels: thrust, torque, power, C_T, C_P, advance ratio, propulsive efficiency (zero at static thrust by definition), figure of merit and power loading (the static measures), and the tonal rotor noise (loading and thickness noise of the blade passing harmonics, with an optional floor reflection) at a microphone. Wire the 'acoustic' interface to an Acoustic Fluid Domain to make the rotor the source of a wave based acoustic model (obstacles, a floor baffle, microphones, field maps). Resolved blades use the domain's precise (interpolated) walls unless 'Wall' says otherwise. 'Sets the speed regime' decides whether the tip speed selects the incompressible or compressible solver.",
            vec![
                fp("domain", Side::Top),
                interface("shaft", Domain::Shaft, false, Side::Left),
                interface("mount", Domain::Mech, false, Side::Bottom),
                interface("acoustic", Domain::Acoustic, false, Side::Right),
            ],
            CfdRotorParams::param_defs(),
        ),
        cc(
            INLET,
            "CFD Gas Inlet",
            "⇶",
            "An opening in a face of the fluid box through which gas enters the flow: wire its domain interface to a projected Face/Line interface on the CFD Fluid Domain (or to 'objects' with an optional bound Geometry Asset describing the opening). Driven by the combustor, reactor or pipe of the gas network wired to its gas interface (mass flow, total enthalpy and composition conserved exactly), or by a given mass flow, temperature and composition. The lattice gets the mass in the cells behind the opening with the jet momentum ṁ·u (u = ṁ/(ρ·A) with the density ρ of the domain's fluid: the lattice is incompressible, so a hot jet enters with its mass flow, not its volume flow), its sensible enthalpy as heat (temperature field of the domain) and its composition as transported species. To the gas network it is a reservoir at the pressure and temperature of the fluid at the opening.",
            vec![
                fp("domain", Side::Top),
                interface("gas", Domain::Gas, false, Side::Left),
                interface("liquid", Domain::Liquid, false, Side::Right),
            ],
            CfdInletParams::param_defs(),
        ),
        cc(
            "cfd_probe",
            "CFD Flow Probe",
            "⌖",
            "Samples the flow at a point: velocity, speed, gauge pressure, its fluctuation (sound pressure, listenable in the Audio tab and usable as the source strength of an acoustic model through 'Study output channel') and temperature.",
            vec![fp("domain", Side::Top), interface("electro", Domain::Fluid, false, Side::Right)],
            CfdProbeParams::param_defs(),
        ),
        cc(
            LIQUID,
            "CFD Liquid Region",
            "≈",
            "Initial liquid fill region (φ = 1) for a CFD Fluid Domain with 'Free surface (VOF)' enabled (`omp-lbm`). Multiple wired liquid regions unite via max(φ). Shape comes from an axis-aligned box/rectangle, sphere/circle, or bound Geometry Asset.",
            vec![fp("domain", Side::Top), interface("electro", Domain::Fluid, false, Side::Right)],
            CfdLiquidParams::param_defs(),
        ),
        cc(
            PARTICLES,
            "CFD Particle Set",
            "∴",
            "Lagrangian point particles seeded into a CFD Fluid Domain (`omp-lbm`): either passive tracers (RK2 trilinear advection) or two-way coupled particles (Schiller–Naumann / Stokes drag and buoyancy with Peskin trilinear force spreading back onto the fluid).",
            vec![fp("domain", Side::Top), interface("electro", Domain::Fluid, false, Side::Right)],
            CfdParticlesParams::param_defs(),
        ),
    ]
}

/// Usage notes of a CFD component kind (component documentation).
pub fn notes(kind: &str) -> &'static str {
    match kind {
        "cfd_domain" => {
            "The domain runs in the `omp-lbm` helper process (CubeCL `wgpu` / `cuda` GPU runtime, Protocol v3). The run log lists the device, the lattice (D2Q9, D3Q19, or D3Q27), precision (FP32 or FP16S), sub-domains, the cell size, the LBM time step and the memory.\n\nCompressibility regimes ('Compressibility'): 'Automatic (from Mach number)' uses the low-Mach incompressible lattice below Ma = 0.30 and switches to the compressible calorically perfect ideal-gas solver (`comp=1`, constant γ, internal total energy equation, p = ρ·R·T, optional Sutherland viscosity μ(T)) for gases in transonic (0.30 ≤ Ma < 1.20), supersonic (1.20 ≤ Ma < 5.00), and hypersonic (Ma ≥ 5.00) regimes. In compressible mode `omp-lbm` locks FP32 storage, computes Δt and θ₀ from the acoustic CFL condition, upgrades 3D D3Q19 to D3Q27 automatically at Ma ≥ 1.20 (when VRAM permits), uses non-reflecting supersonic outflow on downstream faces at Ma ≥ 1.0, disables the automatic startup ramp at Ma ≥ 1.20, and reports temperature, Mach number, and density fields automatically. Limits: calorically perfect ideal gas (`γ = const`) does not model real-gas vibrational excitation (above ~800 K), O₂/N₂ dissociation, ionization, or radiative heating (above ~2000 K), and is unavailable for water, VOF free surfaces, or non-Newtonian rheology.\n\nFluid rheology: 'Newtonian' uses constant kinematic viscosity ν; 'Carreau-Yasuda' computes local shear-rate viscosity ν(γ̇) = ν_∞ + (ν₀ − ν_∞)[1 + (λ·γ̇)^a]^((n−1)/a) directly from the non-equilibrium stress tensor Π_neq in every step (`RHEOLOGY`).\n\nFrozen flow transient thermal/scalar acceleration ('Freeze flow after time'): once t ≥ t_freeze (> 0), sends `FROZEN_FLOW 1` to skip momentum collision/streaming/voxelization and advance only thermal, passive-scalar, and reaction fields over the steady velocity field.\n\nFree surface (VOF): switches the lattice to single-phase liquid/gas interface tracking (`omp-lbm` `fs=1`) with Parker–Youngs normal reconstruction, height-function/PLIC curvature κ, capillary pressure jump Δp = σ·κ, static wall contact angle θ_w (`CONTACT_ANGLE`), regular / JONSWAP wave makers (`WAVE`), and two-way rigid 6-DOF body wetting forces. Seed initial liquid with CFD Liquid Region components. Mutually exclusive with thermal lattices, transported species, gas-jet inlets, rotors, flexible FE parts, and immersed-boundary markers.\n\nMulti-GPU / sub-domains ('Devices'): comma-separated device ids (`0,1` for multi-GPU, `0,0` for intra-GPU) split the lattice along its longest axes; optional 'Device weights' (`auto` by default, `uniform` for equal slabs, or comma-separated positive weights matching 'Devices') proportions slabs across heterogeneous GPUs.\n\nUnits: the lattice is scaled so that the reference speed is the lattice velocity (≤ 0.15); the LBM time step follows as Δt = u_lat·Δx / U_ref. Each Run Setup step advances the lattice by Δt_study / Δt LBM steps (a step shorter than one LBM step skips the flow update).\n\nStartup ('Startup ramp time', automatic by default): an impulsive start (a uniform stream at U∞ next to a body that appears at t = 0, or fluid at rest next to far-field faces at U∞, or a rotor at full speed) sends a pressure wave of about ρ·c·U through the box, ten times the stagnation pressure and more, which the far-field faces reflect for many acoustic transits. Instead, the fluid starts at rest and the far field, the initial flow and the prescribed rotor speeds rise with a quintic smooth step over the ramp; the whole fluid is accelerated uniformly (the force of a frame that accelerates against the stream, as in a wind tunnel that spins up), so no wave leaves the faces and the probe pressures rise without overshoot. The automatic ramp is one acoustic transit of the longest side (√3·N·Δt), or two periods of the lowest acoustic mode of an axis whose faces are 'Parabolic inlet / pressure outlet' (eight transits, 8·√3·N·Δt = 2 × 4·L/c_s, the longest rule that applies, at most a tenth of the run): a channel with a velocity inlet and a pressure outlet reflects sound at both ends and is a quarter-wave resonator with the period 4·L/c_s, and a start faster than that excites the mode (the smooth step of one period still carries about half of its amplitude, two periods a few percent). The run log names the rule and the value and says so when the cap shortens a channel ramp; 0 (impulsive start) gets a model check warning on a channel. The flow after the ramp is that of the impulsive start, delayed by about half the ramp; force coefficients are normalized by the target free stream and rise from zero. A fluid that carries its weight on the lattice (free surface, coupled particles in a box closed along gravity) starts in hydrostatic equilibrium, liquid resting on a floor per column (a falling drop at uniform pressure).\n\nFollowing a body ('follow' wired): the box moves with the body (translation only) and is not an inertial frame: the far field is the free stream minus the body's velocity, and the fluid gets the fictitious force −ρ·a of the body's acceleration (not with heat transfer on, whose lattice volume force is the gravity of the buoyancy).\n\nStability: the run log warns when τ − 1/2 < 0.01 or τ_T − 1/2 < 0.005 on a 2D lattice (no subgrid model; in 3D, Smagorinsky–Lilly LES adds eddy viscosity and subgrid thermal diffusivity with Pr_t = 0.85 plus a local DMP limiter), and when the flow exceeds a lattice velocity of 0.3; a lattice that diverges (non-finite or unphysical temperatures, velocities or loads) stops the run with an error.\n\nCoupling (one exchange per Run Setup step, staggered like the other networks): the poses and velocities of the wired bodies and rotor shafts at the start of the step are sent to the lattice, it runs over the step, and the mean fluid forces and torques of the step act on Chrono during its step. Heat flows reach the thermal network after the step.\n\nFluid–structure coupling: 'Per object' leaves the simplified / detailed choice to each body and rotor; 'Simplified for every object' and 'Detailed for every object' switch the whole domain at once (e.g. as a case parameter, to compare the two on one model).\n\nCFD runs in the Transient study only. By default 3D uses FP16S storage of the distribution functions and the Smagorinsky–Lilly subgrid model (high Reynolds numbers); 2D uses FP32 without a subgrid model.\n\nReactions in the flow ('Reactions in the flow'): after every update of the transported species (at most every 8 LBM steps) each fluid cell burns its fuels over the same time (operator splitting): one global step per fuel, fuel + ν O2 → CO2 + H2O (+ N2), at ω = A·exp(−Ea/(R·T))·[F]^m·[O2]^n (Westbrook & Dryer 1981, Table 2; or A and Ea fitted to Cantera's constant-volume ignition delays at two temperatures). The concentrations are those of the ideal gas at the pressure of the Gas Setup and the cell temperature, so the composition of a fluid parcel follows a constant-pressure reactor at its own temperature. The heat of reaction at T0 enters the fluid temperature: the lattice temperature is the enthalpy above T0 over the fluid's c_p (as for the gas inlets), so heat release, heat carried away and heat stored balance exactly; the rate uses the temperature at which the ambient mixture holds that enthalpy. Integration per cell: the limiting reactant decays exponentially over a substep with the rates of the substep's midpoint (bounded, positive and second order at any stiffness); a substep raises the temperature by at most 'Temperature rise per chemistry substep'. Limits: the lattice is incompressible (constant density, Boussinesq buoyancy with heat transfer on): a gas that burns hot does not expand or accelerate, so the model holds for low heat release (dilute fuel, afterburning of exhaust, ΔT_ad ≲ 0.3·T; the run log warns above) and for reaction zones spread over many cells; a premixed flame is a few tenths of a millimetre thick and runs at a speed set by diffusion and reaction together, which a lattice of millimetre cells does not resolve. Channels: heat release rate [W], <fuel> burned [kg/s], <fuel> conversion (burned / fed through far-field faces and inlets; in steady state 1 − what leaves / what enters), chemistry substeps (most per cell and update); with free surface: liquid mass [kg], liquid volume [m³], interface cells [-].\n\nPrecise walls ('Precise walls', on by default): voxelized solids (bodies, resolved rotor blades) get their wall at the true position inside the cell. The link from a fluid cell to a solid cell carries the distance q to the exact surface (ray–triangle / ray–segment intersection) and the helper uses the linear interpolated bounce-back of Bouzidi, Firdaouss and Lallemand (Phys. Fluids 13, 2001) with the moving-wall term of Ladd, and the reflected momentum for the force. Measured: at 20 cells across a cylinder the drag error is about 1.1 % against about 2.8 % with staircase walls (second order instead of first). Links whose second fluid cell is missing (gaps narrower than two cells) keep the half-way wall ('fallback'). Limits: not available with free surface or the compressible lattice (staircase walls, the run log says so once), not used by immersed-boundary objects, and thermal walls stay staircase for temperature. The setup log has one line 'precise walls: N links, fallback F %'; channels 'precise wall links' [-] and 'wall fallback share' [%] (links that are half-way walls, in percent of all links; shown when precise walls are on). With the option off the model check warns (first order, about 3 % drag error at 20 cells per diameter). Each body and rotor can override it with its own 'Wall' (a domain switch off forces every object to the staircase, an object that asked for 'Precise (interpolated)' is warned). Needs a current `omp-lbm` (`ibb=2`); an older one takes precise walls on a single sub-domain only and cannot switch single objects.\n\nSmooth speed-regime transition ('Smooth speed-regime transition', on by default): (a) a 2D incompressible lattice whose relaxation time comes close to 1/2 (τ − 1/2 < 0.005) switches the subgrid model on (`les=1`, as the 3D lattice always has it); this is a numerical stabilizer, not a turbulence model; (b) the setup log states the regime ('flow regime: incompressible LBM | compressible (<kernel>), Ma_ref = …, set by …, threshold …, margin …'); (c) a warning when the reference Mach number is within ±0.03 of a switch (0.30 incompressible/compressible, 1.20 transonic/supersonic). Each body, rotor and gas-jet inlet has 'Sets the speed regime': off leaves its speed out of the Mach number that selects the solver (the lattice velocity and time step still follow it; needs automatic 'Reference speed'), with a warning when its own Mach number exceeds 0.30. Channels: 'flow regime' (0 incompressible, 1 compressible) and 'regime Mach number'. Off: the solver switches abruptly at Ma 0.30 and 2D lattices near τ = 1/2 are not stabilized (model check warning).\n\nSubgrid model ('Subgrid model', Automatic by default): the Smagorinsky–Lilly eddy viscosity of the incompressible lattice (C_s = 0.1, from the local strain rate; `les`). Automatic: in 2D as before, only as the stabilizer of the regime option when τ − 1/2 < 0.005; in 3D off when the cell Reynolds number U_ref·Δx/ν (= 3·u_lat/(τ − 1/2), the reference speed that sets the time step) is at most 10, because a resolved flow gains nothing from the model and it only adds numerical viscosity (measured at Re = 100 on a cylinder with 16 cells across: −0.4 % in the Strouhal number, +0.5 % in the drag; with it off the 3D lattice equals the 2D lattice to 0.03 %), and on above that. A free surface, heat transfer, the compressible lattice and a non-Newtonian fluid keep it on. On / Off force it; Off with τ − 1/2 < 0.005 is unstable (model check warning). The setup log states the choice and the cell Reynolds number.\n\nCompressible lattice viscosity: the helper realizes the viscosity argument ν of `INIT` as τ₀ = 3ν + 1/2 and μ₀ = (τ₀ − 1/2)·θ₀, so the host sends ν_lat/(3·θ₀) there (θ₀ = 1/3 and the incompressible lattice send ν_lat); the effective viscosity is then the physical one.\n\nGrid refinement ('Grid refinement (factor-two boxes)', on by default; the model check warns when it is off): boxes of the lattice run at half the cell size and half the time step (static levels of `omp-lbm`; acoustic scaling, so the lattice velocity and the physical viscosity are the same on both sides; cell-centred coupling with the complete non-equilibrium populations carried between the levels, Dupuis & Chopard, Phys. Rev. E 67, 2003, and Lagrava et al., J. Comput. Phys. 231, 2012; second order, the velocity jump across a level face is 4·10⁻³ of the centre velocity at 16 cells across a channel and falls by 4 with every halving of the cell). An object (body, rotor) gets a box when it spans fewer cells than 'Refinement target (cells across an object)' (smallest extent of its bounding box; a rotor: its diameter), or when its own 'Refinement' says Refine; 'No refinement' never. A point probe gets a box only with 'Refine': a cube of half-width max(margin·target/2, 4) cells. The box of an object is its bounding box grown on every side by max('Refinement box margin' × its size, 4) cells, cut to whole base cells and clipped to 4 cells inside a closed domain face (3 inside a periodic one: the layer of cells next to a wall, far-field, inlet or outlet face is flagged and the helper wants 3 cells of plain fluid around a box). The helper takes one box per lattice, so the boxes are merged into their bounding box; while that box needs more fine cells (2^D per base cell) than 'Refinement budget' × the base cells (0: no box at all), or collides with a solid, the box of the largest object is dropped first, with a log line. Limits of the helper: no refinement with heat transfer, the compressible lattice, free surface, transported species or reactions, immersed boundaries, particles, porous or fan zones, volume forces (actuator disks, gas jet inlets), non-Newtonian fluids, magnetohydrodynamics, frozen flow, flexible structures, several devices. An object stands inside a box when it lies wholly in it with 3 cells to spare; the box is grown to hold a solid that it would cut or that lies in the 3-cell band around it, and dropped when it cannot (the log says which). Moving and turning solids move inside the box with the current `omp-lbm` (it moves objects on its levels): a box that one translating object alone asks for follows it with the current helper (it shifts by whole cells with the object, so it is sized for the sphere (2D: circle) about the object's origin that holds the shape turning, plus the margin above, without travel; the object must be alone in the box and within 3 cells of nothing else, the box cannot cross a periodic face or come within 4 cells of a closed one, and the run log says so and warns once where the box stops following, after which it stays where it is). A fixed box (another object in it, a second component that asks, an older helper, or an explicit 'Refinement travel' of the object, which switches the following off) does not follow: it is sized to hold the whole volume the object sweeps, which is the sphere (2D: circle) about its origin that holds the shape, or for a rotor on a fixed mount the disk its blades turn in, plus the 'Refinement travel' of the object in every direction and the margin above; a box that does not fit the budget is dropped with a log line. A solid that moves but gets no box of its own is held by the box with its swept volume as well. An object that comes within 3 cells of a face of the box switches the refinement off: the run log then warns at that time and names the object, the object continues on the base lattice and the force of the block of steps around it can read about 10 % low, so give the travel generously. An older helper that cannot move objects on levels switches the refinement off at the first move and sends no box for a model that has a moving or turning solid at the start; one that cannot hold objects on levels (older still) refines around probes only and keeps every solid, inlet and wall 3 cells from a box. The box runs through the startup ramp and the hydrostatic start with the current helper; an older one refines only without them ('Startup ramp time' 0). The run log gives the box and the fine cells, the reason why no box was sent when a component asked for one, and every `refinement off` line of the helper (also when it switches the refinement off while running because a solid comes too close to the box). Channels 'refinement levels' and 'refined cells' (fine cells, ghost layer excluded; shown when a level runs, 0 after the helper switched it off). Not conservative to round-off: the mass drifts by about 10⁻⁸ of the total per step. Force and field output use the base lattice (its cells under a box hold the restricted fine solution).\n\nProbe sampling ('Probe sampling'): 'Interpolated' (default) samples every probe, approach-flow sample, actuator-disk ring, inlet probe and particle drag sample linearly between the centres of the 4 (2D) or 8 (3D) cells around it, second order in the cell size (`omp-lbm` `probe=2`; solid and gas cells are left out and the weights renormalized); 'Nearest cell' takes the cell that contains the point (first order, the behavior of older helpers; `PROBEMODE nearest`). Plane and volume output are not probes and do not depend on it. Probes inside a refinement box are sampled on its fine cells."
        }
        "cfd_body" => {
            "Porous / fan blockage ('Geometry from' = 'Porous / fan blockage'): represents baffles, filters, heat sinks, radiators, or axial fans as an axis-aligned porous/fan body-force box (`POROUS`) applying semi-implicit Darcy resistance −(ν/K)·u, Forchheimer inertial drag −C₂·|u|·u, and optional axial fan pressure rise (Δp₀ − k_fan·u_n·|u_n|)·f̂/(ρ·L_fan) directly in the fluid without needing explicit blades or pore-scale mesh resolution.\n\nFlexible bodies: wire 'body' to a connection area of an FE part that holds its whole wetted surface (in the FE part editor: an area with 'All nodes'): a solid's boundary faces, a shell's elements (both sides wetted), or beam / cable elements with their section. A 2D domain couples beams and cables in the x–y plane, and shells and solids through their cross-section with the plane z = the box center's z (the part must cross it). The part must use the elastic physics (not a multiphysics part); modally reduced parts work (the loads on their internal nodes are projected on the modes).\n\nCoupling, simplified: the part's surface in its initial shape (a shell as a slab two cells thick, beams as prisms at least two cells wide) is voxelized as a rigid solid that follows the best-fit rigid motion of the nodes (centroid, Horn's rotation, mean velocity, angular velocity), and the resultant force and torque of the momentum exchange are spread over the nodes like on a rigid body (area / length weights). It captures the overall load and the rigid motion, not the load distribution.\n\nCoupling, detailed (immersed boundary method, Uhlmann direct forcing): markers about 'Marker spacing' cells apart on every element of the surface (sub-triangles of the faces; rings around beam sections that turn with the beam nodes — bending and twist —, or a line of markers when the section is thinner than the spacing) move with the deformed structure: every LBM step the fluid velocity at each marker is interpolated and the fluid gets the force that brings it to the marker's velocity (between two exchanges the markers advance with the best-fit rigid motion plus their own deformation velocity, so spinning blades stay on their circles). The mean marker forces of the step go, with the weights that place each marker on its element, to the element's nodes, and the moments of the section markers about a beam's axis to its rotational nodes: pressure and shear act element-wise, so bending, twist, flutter and aeroelastic deflection follow from the fluid. The domain's 'Immersed boundary forcing passes' repeat the forcing within each LBM step (multi-direct forcing) for a tighter wall. Rigid bodies can use it too (the marker forces add up to the resultant). The surface pressure is sampled by probes 'Pressure / wall-model probe distance' cells off the surface, outside the diffuse forcing band (shells: the difference between the probes on both sides); it is stored with the result frames and colors the FE part in the 3D view of the CFD results; channels: max. / min. surface pressure, min. C_p, elastic deformation (mean deviation from the best-fit rigid motion), max. displacement, max. nodal fluid load. The forcing is diffuse over about two cells, so the probes still need the thinnest feature (chord, diameter) resolved with several cells (≥ 8 for pressure distributions near leading edges). At high Reynolds numbers, where the first cells lie outside the viscous sublayer, switch on the 'Log-law wall model': the markers then impose the log-law slip velocity (closed surfaces), so the wall shear follows the log law instead of the under-resolved velocity gradient. The fluid enclosed by a closed marker surface (solids, beam tubes, rigid bodies, rotor blades) is accelerated with the body by the markers; its momentum rate (volume × fluid density × the acceleration of the rigid motion, with the rotational terms) is added back to the loads.\n\nStaggered coupling: one exchange per Run Setup step (structure state at the start, the mean fluid loads of the step act during it). Light structures in a dense fluid (water) can become unstable (added mass): use a smaller Run Setup step and a 'Load relaxation' below 1. For spinning flexible blades set 'Highest surface speed expected' to the tip speed so that the lattice time step resolves it.\n\nGeometry from the wired body: its Chrono visualization (box, sphere, cylinder, mesh, convex hull) in the body frame; 2D uses its x–y outline. Unwired, the body is fixed at its position.\n\nGravity: with 'Gravity' on in the domain and the body, the weight of the displaced fluid, −ρ·V·g, acts at the centroid of the shape's volume (2D: area × the box's z size; the shape must be closed). FE parts: solids get the hydrostatic pressure on their surface faces (select the whole surface), shells and beams the displaced volume of their thickness or section. The fluid is taken to surround the whole shape, also where it touches a wall or leaves the box.\n\nForces: the fluid force (`omp-lbm` force field on the solid cells) and its torque about the body's reference point act on the wired body when 'Apply the fluid force' is on. Channels: force and torque components, drag (along U∞) and lift (perpendicular: in 2D in the x–y plane, in 3D towards −gravity), C_d and C_l from the reference area, the lift/drag ratio L/D, heat flow, film coefficient, approach speed.\n\nHeat: with the heat interface wired, the wall temperature is the temperature of that thermal node, and the heat flow into the fluid leaves the node (correlation: implicit conductance h·A to the local fluid temperature; resolved: the energy the wall-adjacent fluid cells held at the wall temperature give the fluid in the step).\n\nVOF wall pressure → FE loads ('VOF wall pressure → FE loads', FE solid, free-surface domain, simplified coupling): the part is voxelized as before (it shapes the liquid) but its nodal loads are the wall pressure of the liquid mapped onto the elements (`cfd/vof_fe.rs`): p is sampled 1.5 cells off the centroid of every surface triangle along the outward normal, a moving least-squares plane fit gives p at the quadrature points (hydrostatics exact), and the consistent nodal forces are −p n dA. Gauge pressure of the gas is zero; a sample is dry when its pressure is below a quarter of a cell of hydrostatic head and is then left out of the fit. Channels: 'wall pressure force x, y, z' and 'mean wall pressure', 'max. wall pressure'. Check: a liquid column of depth h on a horizontal face of area A loads it with ρ g h A.\n\nWall (voxelized shape, simplified coupling): 'Domain setting' follows the domain's 'Precise walls' (on: interpolated bounce-back, second order), 'Precise (interpolated)' asks for it (the domain switch off wins and the run warns), 'Voxel staircase' keeps this body's wall half-way along the cell links (first order). The detailed coupling ignores it (the immersed boundary markers are the wall).\n\nSets the speed regime: 'Highest surface speed expected' enters the reference Mach number that selects the incompressible or compressible solver of the domain; off leaves it out of that Mach number (it still sets the lattice velocity and time step).\n\nGrid refinement ('Refinement'): 'Domain setting' follows the domain's 'Grid refinement' (a box around a body that spans fewer cells than the refinement target), 'Refine' asks for a box, 'No refinement' never. With the current helper a body that follows a body which is not fixed in space moves and turns inside its box ('Refinement travel' sizes the path: the box does not follow the body); an older helper holds no moving objects on its levels and a lattice with immersed boundaries is not refined (see the domain), so the run log may say that no box was sent."
        }
        "cfd_rotor" => {
            "Actuator disk (default): the disk (two cells thick, from the hub to the tip) is split into 12 annuli. After every exchange the lattice velocity is sampled on a ring in each annulus; blade element theory gives the section loads from the relative wind (axial inflow, blade speed minus swirl), the blade angle β = atan(pitch/(2πr)), the chord of the taper and a NACA 00xx polar (lift slope 0.9·2π, stall at 12°, flat plate beyond), with Prandtl's tip loss. The thrust and the swirl force of each annulus act on the fluid cells of the annulus (opposite sign, `omp-lbm` force field), so the lattice computes the slipstream, the induced inflow and the interaction with bodies, the ground or other rotors. The LBM time step follows the slipstream speed, not the tip speed. Use ≥ 10 cells across the diameter.\n\nImmersed-boundary blades: the same blade geometry (without thickening) carries immersed boundary markers that turn with the rotor every LBM step (rigid rotation between the exchanges); thrust, torque and side loads are the sums of the marker forces. Smooth loads from ≥ 4 (better ≥ 8) cells across the chord; the LBM time step follows the tip speed. Flexible blades: build the blades as FE parts fixed to a hub body that a revolute joint and motor turn, and couple each blade with a CFD Immersed Body (detailed coupling).\n\nResolved blades: the blades are generated from the geometry (constant geometric pitch, NACA 00xx sections, linear taper; sections thinner than 1.6 cells are thickened) and re-voxelized as they turn; the loads are the momentum exchange on the staircase blades (time-averaged over every LBM step). This needs a 3D domain and a lattice far finer than the actuator disk (≥ 100 cells across the diameter, blade chords ≥ 10 cells); coarser, the loads are dominated by voxelization errors.\n\nCoupling: the shaft speed and angle come from Chrono; the aerodynamic torque about the axis loads the shaft (as a torque between the shaft and the air), the thrust and the remaining forces and moments act on the mount body. The yaw reaction reaches the mount through the drive: wire the motor's (or engine's) 'housing' interface to the mount body and its stator takes the reaction of the drive torque. Without a shaft (speed rpm(t)) the drive is taken to sit on the mount, which then also takes the aerodynamic torque about the axis. Coefficients use n = rpm/60, D, the fluid density and the axial flow speed V of the far field (seen by the rotor): C_T = T/(ρn²D⁴), C_P = P/(ρn³D⁵), J = V/(nD), η = T·V/P (V: the rotor's speed through the air along its axis, so η = 0 at static thrust), figure of merit T^1.5/(P·√(2ρA)) and power loading T/P (the hover and test-stand measures).\n\nNoise: the tonal noise of a propeller is aerodynamic: the steady blade loads (thrust and drag) and the displaced volume of the blades, turning with the rotor, radiate at the blade passing harmonics m·B·n. Each annulus of each blade is a compact source of the Ffowcs Williams–Hawkings equation (Farassat's Formulation 1A for the loading, the displaced volume for the thickness), evaluated at its retarded time over one blade passing period and Fourier transformed: the SPL per harmonic at the microphone (near field and the floor reflection included), the tonal OASPL and the sound pressure (the sum of the harmonics at the present blade position). In the far field this is Gutin's formula; the channel 'SPL BPF1 Gutin' gives Gutin's value of thrust and torque lumped at 0.8 R for comparison. Not included: unsteady loading (inflow distortion, ingested turbulence, blade–vortex and stand interaction), broadband (trailing-edge and turbulence-ingestion) noise and forward flight; at low tip Mach numbers these often exceed the steady tones, notably on the axis, where steady loads radiate no tones.\n\nWave based acoustics with scatterers: wire the 'acoustic' interface to an Acoustic Fluid Domain whose Acoustics (WBM) analysis is in the 'Acoustic model built on the map' mode (Transient study). At the end of the run each blade passing harmonic m·B·Ω within the analysis band becomes a ring of equivalent point sources per annulus (a monopole for the thickness noise, a pair of opposite monopoles for the force of each blade element, with the azimuthal phase e^(−i·m·B·φ) of the rotating source) built from the loads and speed averaged over the second half of the run, and the wave based model is solved at those frequencies only. The harmonic amplitudes come from the Ffowcs Williams–Hawkings model, not from the sampled time signal, so there is no aliasing at the output interval. The model's speed of sound and density (the fluid domain's) set the wavelength: use the same values as the CFD domain. A rigid floor belongs to the acoustic model (a baffle), not to this rotor's 'floor' attribute.\n\nReversed rotation: with a negative shaft speed (against the 'Rotation' sense of the blades) the blades turn the other way round the thrust axis and meet the air with their trailing edge first. The loads are those of the blade element model for that relative wind: the thrust is the force on the blades along the thrust axis (it changes sign with the flow through the disk) and the tangential force is counted along the actual motion, so a driven rotor shows drag whichever way it turns. The Ffowcs Williams–Hawkings source follows: blade azimuth φ = φ₀ − |Ω|t, the loading force turning with the blade, the thickness noise from the same blade volume, and Gutin's formula with the drag torque in the direction of motion. The harmonics are those of |Ω| (m·B·|Ω|/2π); the sense of rotation appears only in their phase. The blade element polar is that of a symmetric section behind a twisted blade: with reversed flow it gives a poor estimate of the loads, so the tones of a rotor that runs reversed are indicative.\n\nAudio: the Audio tab lists the tonal sound pressure of the rotor at its microphone, synthesized at the audio sample rate from the harmonic amplitudes and phases of the Ffowcs Williams–Hawkings model: p(t) = Σ Re(Q̃_m e^(i·m·B·φ(t))) with the signed blade angle φ(t) integrated over the run (a speed ramp sweeps the tones; a speed that goes through zero and reverses turns φ back: the phase is continuous, each tone falls to zero frequency and rises again, with no click and no fold at the reversal, and the amplitudes follow the loads, which vanish with the speed). It is labelled tonal: steady loading and thickness noise only, no broadband or unsteady-load noise.\n\nSeveral rotors: a model with two or more rotors also gets their sum at one combined microphone, the centroid of the rotors' own microphones (rotors with the same microphone position, as with the same 'Microphone distance' and angle on rotors that are arranged alike, share exactly that point, otherwise it lies between them; the floor of each rotor applies to its own contribution). Every rotor is evaluated at that point from its own position, axis, blade angle (its angle integrated over the run: rotors at the same speed keep their phase relation), loads and retarded time. Channels on the first CFD Fluid Domain with a rotor: 'sound pressure (all rotors)', 'SPL BPF1 … (all rotors)' and 'tonal OASPL (all rotors)'. The pressure is the sum of the rotors' pressures. For each harmonic the lines of the rotors whose frequencies differ by less than 2 % are added as complex amplitudes (two identical rotors in phase give +6 dB over one; half a blade passing period apart (a quarter turn of a two-blade rotor) the odd harmonics cancel and the even ones give +6 dB), lines further apart add in power (the sum of the squares of the RMS pressures; the time signal beats at their difference frequency). Their instantaneous sum changes with the relative phase of the rotors, so the levels of rotors at nearly the same speed follow the beat. The Audio tab lists the combined track next to the track of each rotor.\n\nWall (resolved blades): 'Domain setting' follows the domain's 'Precise walls' (on: interpolated bounce-back on the re-voxelized blades, second order), 'Precise (interpolated)' asks for it (the domain switch off wins and the run warns), 'Voxel staircase' keeps this rotor's blades half-way walls (first order). Actuator disks and immersed-boundary blades do not use it.\n\nSets the speed regime: the tip speed (actuator disk: the slipstream speed) enters the reference Mach number that selects the incompressible or compressible solver of the domain; off leaves it out of that Mach number (it still sets the lattice velocity and time step).\n\nGrid refinement ('Refinement', size: the rotor diameter): 'Domain setting' follows the domain's 'Grid refinement', 'Refine' asks for a box, 'No refinement' never. The blades turn inside the box with the current helper: the box holds the disk they turn in plus 'Refinement travel' in every direction (a rotor on a fixed mount: none beyond the margin; on a body that can move: one rotor diameter), and the refinement switches off with a warning when a blade region comes within 3 cells of a face of the box; an older helper refines no turning rotor. A rotor that turns, and an actuator disk (volume forces), keep the helper from refining; the run log gives the reason."
        }
        "cfd_inlet" => {
            "Gas jet mode: conservation across the coupling (gas interface wired): in every Run Setup step the gas network delivers the mean mass flow ṁ and total enthalpy flow Ḣ into the inlet's reservoir; the lattice receives exactly ṁ·Δt as mass (spread over the LBM steps of the step and over the source cells behind the opening), the sensible enthalpy ṁ·(h(T_in) − h(T0)) of that gas (h at its composition, T0 the domain's fluid temperature) as heat of the temperature field, carried as the equivalent temperature T0 + (h(T_in) − h(T0))/c_p of the domain's fluid, and the mass fractions of the transported species. The rest of the enthalpy, ṁ·h(T0) (formation enthalpy of the composition), stays with the species (frozen composition). Channels: 'mass flow into the box' (= minus the reservoir's 'mass flow into network'), 'sensible heat flow into the box', 'gas temperature', 'equivalent temperature', 'jet velocity', 'opening area', the gas network's 'enthalpy flow into network' of the same component. Without a temperature field in the domain ('Heat transfer and buoyancy' or 'Passive temperature field') the enthalpy is not carried (model check warning).\n\nModel: the lattice fluid has the constant density ρ of the domain (Boussinesq): the jet enters with the mass flow of the gas, at the velocity ṁ/(ρ·A), not with the larger volume flow of the hot gas; its momentum is ṁ·u. The back-pressure seen by the gas network is the ambient pressure of the Gas Setup plus the gauge pressure of the lattice at the opening.\n\nWave maker mode ('Wave maker (regular / JONSWAP)', 'Free surface (VOF)' only): drives time-varying VOF fill fraction / elevation η(t) and Airy (monochromatic or JONSWAP irregular spectrum) orbital velocity profile (u_n(z,t), u_v(z,t)) on the connected domain face (`WAVE`).\n\nSets the speed regime (gas jet): the jet speed ṁ/(ρ·A) of an inlet with its own mass flow enters the reference Mach number that selects the incompressible or compressible solver of the domain; off leaves it out of that Mach number (it still sets the lattice velocity and time step; an inlet fed by the gas network never enters the automatic reference speed)."
        }
        "cfd_probe" => {
            "Samples the lattice at the point after every exchange (interpolated between cell centres by default, or the nearest cell: the domain's 'Probe sampling'). The gauge pressure is c_s²·(ρ − 1) in lattice units scaled by ρ·(Δx/Δt)²; the lattice Boltzmann method is weakly compressible, so acoustic waves travel at the lattice speed of sound, not the physical one: use the fluctuation for hydrodynamic (near-field) pressure, not for far-field acoustics.\n\nFW-H surface mode: far-field noise from a permeable Ffowcs Williams–Hawkings surface (Farassat 1A, source-time form, medium at rest; `cfd/fwh.rs`). A sphere of radius 'Surface radius' around 'Position' is covered with Gauss–Legendre panels; every exchange the lattice samples p\u{2032}, u (and ρ\u{2032} = p\u{2032}/c₀²) on them. Observer pressure at time t: 4π p\u{2032}(x, t) = Σ A [ρ₀ U̇ₙ/r + L̇_r/(c₀ r) + L_r/r²] at the retarded time t − r/c₀, with Uₙ = (ρ/ρ₀)uₙ, L = p\u{2032}n + ρ u uₙ. The step of the study must resolve the frequencies of interest (at least 10 samples per period) and the run must last longer than the largest travel time r/c₀ before an observer hears anything (the channel is zero until all panels have arrived). Channels: p\u{2032} at observer i [Pa] and OASPL at observer i [dB re 20 µPa, running r.m.s. since the first full arrival]; scalar results: OASPL and peak p\u{2032} per observer. The domain must be at rest relative to the medium (a free stream is carried through the surface as a flux term but convection of the sound is not modelled; use low Mach numbers), and must not follow a body or use the strong coupling. Check: a compact monopole radiates p = ρ₀ q̇(t − r/c₀)/(4π r); a transverse force dipole F gives p = (cos θ/(4π c₀ r)) Ḟ(t − r/c₀).\n\nGrid refinement ('Refinement'): 'Refine' puts a box of half-width max(margin·target/2, 4) cells (domain 'Refinement box margin' and 'Refinement target') around the point, so it is sampled on cells of half the size; 'Domain setting' sends no box. The box stays 4 cells inside a closed domain face and is grown to hold any solid it would cut (an older helper keeps it 3 cells from solids)."
        }
        LIQUID => {
            "Defines an initial liquid volume (fill fraction φ = 1) inside a CFD Fluid Domain with 'Free surface (VOF)' switched on. Regions wired to the same domain combine by union (`max(φ)`). Shapes can be an axis-aligned box/rectangle, sphere/circle, or bound Geometry Asset."
        }
        PARTICLES => {
            "Seeds a set of point particles inside the domain from a deterministic RNG (`seed`).\n\nPassive tracers: advected by RK2 midpoint trilinear interpolation of fluid velocity (supported in free-surface runs).\n\nTwo-way coupled: integrates Schiller–Naumann / Stokes drag and buoyancy with semi-implicit exponential relaxation, spreading the opposite fluid impulse cleanly onto the lattice force field via Peskin trilinear interpolation (point-particle approximation valid for d ≲ 0.5·Δx; larger resolved bodies should use CFD Immersed Body; also supports free-surface runs in wetted cells). Particles bounce off solid walls with normal restitution e and deactivate on leaving far-field boundaries.\n\nChannels: active count, mean x/y/z [m], mean speed [m/s], mean vx/vy/vz [m/s], max speed [m/s], kinetic energy [J].\n\nDroplets (parcels): the parcels are advanced by `cfd/spray.rs` on the host with the gas velocity the lattice has at their position (sampled each exchange and held over it): Schiller–Naumann drag with the exact exponential update, gravity with buoyancy, optional d²-law evaporation (Spalding number, Ranz–Marshall Sh/Nu, Clausius–Clapeyron vapor pressure; gas density, viscosity, conductivity, heat capacity and temperature from the domain) and Finnie erosion of one wall face. Enabling 'Two-way coupling' feeds evaporated vapor mass (`SOURCE`), convective/latent cooling heat, and droplet drag/vapor momentum reaction (`VFORCE`) back into the CFD domain. Channels: airborne parcels, evaporated mass, evaporated mass fraction, mean diameter, mean d², mean droplet temperature, mean x, y, z, mean speed, wall impacts, eroded volume (parcel weights applied), peak erosion depth, and (when two-way) spray heat to gas, droplet force to gas x/y/z."
        }
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_mode_combination_follows_the_domain_switch() {
        // domain on: "Domain setting" means precise, each object may choose the staircase
        assert!(precise_wall(true, WALL_MODES[0]));
        assert!(precise_wall(true, WALL_MODES[1]));
        assert!(!precise_wall(true, WALL_MODES[2]));
        // domain off: every object is a staircase, an explicit "Precise" is vetoed
        assert!(!precise_wall(false, WALL_MODES[0]));
        assert!(!precise_wall(false, WALL_MODES[1]));
        assert!(!precise_wall(false, WALL_MODES[2]));
        assert!(precise_wall_vetoed(false, WALL_MODES[1]));
        assert!(!precise_wall_vetoed(false, WALL_MODES[0]));
        assert!(!precise_wall_vetoed(false, WALL_MODES[2]));
        assert!(!precise_wall_vetoed(true, WALL_MODES[1]));
    }
}
