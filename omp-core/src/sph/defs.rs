//! Component definitions and open-literature fluid presets for SPH fluid analysis (`Cat::Cfd`).

use crate::comp_def::{Cat, CompDef, Dim, Domain, InterfaceDef, Side, interface};
use crate::model::FnSpec;

pub const DIMS: &[&str] = &["2D (x–y plane)", "3D"];
pub const PLANES: &[&str] = &["x–y (z normal)", "x–z (y normal)", "y–z (x normal)"];
pub const DETAIL_LEVELS: &[&str] = &[
    "Draft (coarse, fast)",
    "Standard (balanced)",
    "Fine (high detail)",
    "Ultra (very fine)",
    "Custom (particles across)",
    "Custom (spacing Δx)",
];
pub const REGION_DETAIL_LEVELS: &[&str] = &[
    "Inherit from domain",
    "Draft (coarse)",
    "Standard",
    "Fine",
    "Ultra",
    "Custom (particles across)",
    "Custom (spacing Δx)",
];
pub const BODY_DETAIL_LEVELS: &[&str] = &[
    "Match domain",
    "Coarse (0.7×)",
    "Fine (1.5×)",
    "Ultra (2.0×)",
    "Custom (sampling factor)",
    "Custom (spacing Δx)",
];
pub const OUTPUT_DETAILS: &[&str] = &["Auto (match particles)", "Custom"];
pub const PACKING_MODES: &[&str] =
    &["Cartesian lattice", "Staggered (HCP / triangular)", "Jittered lattice (anti-aliasing)"];
pub const SOLVERS: &[&str] = &["DFSPH (incompressible, fast)", "δ-WCSPH (weakly compressible)"];
pub const KERNELS: &[&str] = &["Wendland C2", "Cubic spline"];
pub const FLUIDS: &[&str] = &[
    "Water (20 °C)",
    "SAE 5W-30 Oil (80 °C)",
    "Ethylene Glycol 50% (20 °C)",
    "Liquid Oxygen (90 K)",
    "Honey / Viscous",
    "Liquid Metal (GaInSn)",
    "Custom",
];
pub const RHEOLOGIES: &[&str] = &["Newtonian", "Carreau-Yasuda"];
pub const WALL_MODES: &[&str] = &["Closed box", "Open top (tank)", "Open all (free)", "Geometry asset"];
pub const LIQUID_SOURCES: &[&str] = &["Box / rectangle", "Sphere / circle", "Cylinder", "Geometry asset"];
pub const BODY_SOURCES: &[&str] = &["Wired body", "Geometry asset"];
pub const BODY_SHAPES: &[&str] = &["Box", "Sphere", "Cylinder"];
pub const BODY_HEATS: &[&str] = &["Adiabatic", "Resolved (SPH wall conduction)"];
pub const INLET_OPENINGS: &[&str] = &["Rectangle", "Circle"];

/// Whether `kind` belongs to the SPH fluid module.
pub fn is_sph(kind: &str) -> bool {
    matches!(kind, "sph_domain" | "sph_liquid" | "sph_body" | "sph_inlet" | "sph_probe")
}

/// Whether the `liquid` hydraulic network interface of `sph_inlet` `id` is wired.
pub fn inlet_liquid_wired(p: &crate::model::Project, id: u32) -> bool {
    p.connections
        .iter()
        .any(|k| (k.a.comp == id && k.a.interface == "liquid") || (k.b.comp == id && k.b.interface == "liquid"))
}

/// Resolve domain baseline particle spacing `Δx` [m] from the domain detail preset or custom input.
pub fn resolve_dx(detail: &str, dim3: bool, size: [f64; 3], particles_across: i64, explicit_dx: f64) -> f64 {
    let l_max =
        if dim3 { size[0].abs().max(size[1].abs()).max(size[2].abs()) } else { size[0].abs().max(size[1].abs()) }
            .max(1e-4);
    match detail {
        "Draft (coarse, fast)" => l_max / (if dim3 { 20.0 } else { 50.0 }),
        "Standard (balanced)" => l_max / (if dim3 { 32.0 } else { 80.0 }),
        "Fine (high detail)" => l_max / (if dim3 { 48.0 } else { 120.0 }),
        "Ultra (very fine)" => l_max / (if dim3 { 64.0 } else { 160.0 }),
        "Custom (particles across)" => l_max / (particles_across.clamp(4, 512) as f64),
        _ => explicit_dx.max(1e-5),
    }
}

/// Resolve an independent per-region or per-emitter particle spacing `Δx` [m].
/// Non-inherited spacings are bounded to `[0.25 × domain_dx, 2.0 × domain_dx]` so particle counts
/// and kernel support stay well-conditioned relative to the parent domain.
pub fn resolve_region_dx(
    detail: &str,
    domain_dx: f64,
    dim3: bool,
    span: f64,
    particles_across: i64,
    explicit_dx: f64,
) -> f64 {
    let ddx = domain_dx.max(1e-5);
    let l_max = span.abs().max(1e-4);
    let raw = match detail {
        "" | "Inherit from domain" => return ddx,
        "Draft (coarse)" => l_max / (if dim3 { 8.0 } else { 20.0 }),
        "Standard" => l_max / (if dim3 { 16.0 } else { 40.0 }),
        "Fine" => l_max / (if dim3 { 24.0 } else { 64.0 }),
        "Ultra" => l_max / (if dim3 { 36.0 } else { 96.0 }),
        "Custom (particles across)" => l_max / (particles_across.clamp(2, 512) as f64),
        _ => explicit_dx.max(1e-5),
    };
    raw.clamp((0.25 * ddx).max(1e-5), 2.0 * ddx)
}

/// Resolve an independent immersed-body boundary particle spacing `Δx_b` [m].
/// Multi-layer volumetric shells (`boundary_layers >= 2`) expand inward to cover kernel support
/// `2h` with exact geometric mass `ψ_b = ρ₀·Δx_b^d`, while single-layer shells (`boundary_layers == 1`
/// or open surfaces) apply Akinci et al. (2012) volume normalization `ψ_b = ρ₀ / Σ W`.
pub fn resolve_body_dx(detail: &str, domain_dx: f64, factor: f64, explicit_dx: f64) -> f64 {
    let ddx = domain_dx.max(1e-5);
    let raw = match detail {
        "" | "Match domain" => return ddx,
        "Coarse (0.7×)" => ddx / 0.7,
        "Fine (1.5×)" => ddx / 1.5,
        "Ultra (2.0×)" => ddx / 2.0,
        "Custom (sampling factor)" => ddx / factor.clamp(0.5, 2.5),
        _ => explicit_dx.max(1e-5),
    };
    raw.clamp((0.4 * ddx).max(1e-5), 2.0 * ddx)
}

/// Resolve 2D slice pixel resolution and 3D volume voxel resolution from the output detail setting.
pub fn resolve_output_grid(
    output_detail: &str,
    dim3: bool,
    extent_2d: [f64; 2],
    size: [f64; 3],
    dx: f64,
    custom_frame_px: i64,
    custom_vol_cells: i64,
) -> (usize, usize) {
    let dx = dx.max(1e-5);
    match output_detail {
        "Auto (match particles)" => {
            let l2 = extent_2d[0].abs().max(extent_2d[1].abs()).max(dx);
            let frame_px = ((1.6 * l2 / dx).round() as usize).clamp(96, 384);
            let l3 = size[0].abs().max(size[1].abs()).max(size[2].abs()).max(dx);
            let vol_cells = if dim3 { ((1.25 * l3 / dx).round() as usize).clamp(32, 160) } else { 0 };
            (frame_px, vol_cells)
        }
        _ => (custom_frame_px.clamp(24, 512) as usize, custom_vol_cells.clamp(12, 192) as usize),
    }
}

/// Map a [`PACKING_MODES`] choice string to the compact solver code (`0` = Cartesian,
/// `1` = Staggered half-cell shifts, `2` = Jittered anti-aliased lattice).
pub fn packing_code(mode: &str) -> u8 {
    if mode.starts_with("Staggered") {
        1
    } else if mode.starts_with("Jittered") {
        2
    } else {
        0
    }
}

/// Open-literature thermophysical properties `(rho0 [kg/m^3], nu [m^2/s], k [W/(m*K)], cp [J/(kg*K)], beta [1/K], sigma [N/m], T0 [K])`.
/// Sources: NIST WebBook (Water 20 °C, LOX 90 K), Incropera & DeWitt (engine oil 80 °C),
/// Melinder (2010, EG 50%), Yanniotis et al. (2006, honey), Plevachuk et al. (2014, GaInSn).
pub fn fluid_props(name: &str) -> (f64, f64, f64, f64, f64, f64, f64) {
    match name {
        "Water (20 °C)" => (998.2, 1.004e-6, 0.598, 4184.0, 2.07e-4, 0.0728, 293.15),
        "SAE 5W-30 Oil (80 °C)" => (835.0, 1.60e-5, 0.138, 2130.0, 7.00e-4, 0.0300, 353.15),
        "Ethylene Glycol 50% (20 °C)" => (1072.0, 3.80e-6, 0.390, 3280.0, 5.00e-4, 0.0560, 293.15),
        "Liquid Oxygen (90 K)" => (1141.0, 1.71e-7, 0.152, 1699.0, 4.06e-3, 0.0132, 90.19),
        "Honey / Viscous" => (1420.0, 5.60e-3, 0.500, 2200.0, 3.00e-4, 0.0650, 293.15),
        "Liquid Metal (GaInSn)" => (6360.0, 3.40e-7, 24.0, 365.0, 1.24e-4, 0.5330, 293.15),
        _ => (1000.0, 1.0e-5, 0.60, 4180.0, 2.1e-4, 0.0728, 293.15),
    }
}

fn fluid_if(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Fluid, false, side)
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `sph_domain`.
    pub struct SphDomainParams {
        dim: choice("Dimension", "Domain", DIMS, DIMS[0])
            .help("Spatial dimensionality of the SPH solver: 2D solves in the selected plane (forces, volumes, and heat flows scale with the out-of-plane box span); 3D solves full volumetric particles and 6-DOF rigid-body FSI."),
        plane: choice("2D slice / view plane", "Domain", PLANES, PLANES[0])
            .help("Orientation of the 2D simulation plane (in 2D mode) or the exported mid-domain 2D slice plane (in 3D mode)."),
        center: vec3("Domain center", "Domain", "m", [0.5, 0.4, 0.3])
            .help("World-space center of the SPH domain bounding box (overridden by the asset AABB when Container walls = Geometry asset)."),
        size: vec3("Domain box size", "Domain", "m", [1.0, 0.8, 0.6])
            .help("Full side lengths [Lx, Ly, Lz] of the SPH domain bounding box. In 2D, the out-of-plane length sets the effective depth for mass, forces, torques, and heat transfer."),
        wall_mode: choice("Container walls", "Domain", WALL_MODES, WALL_MODES[1])
            .help("Outer container boundary condition: Closed box surrounds all faces with dummy wall particles; Open top leaves the face opposing gravity open (tank); Open all removes container walls (free jet/droplet); Geometry asset builds walls from a bound CAD/mesh asset."),
        detail: choice("Particle detail", "Resolution", DETAIL_LEVELS, DETAIL_LEVELS[1])
            .help("Baseline particle resolution used for container walls and any wired liquid region or emitter set to 'Inherit from domain'. Presets auto-scale spacing Δx to the longest domain side (3D: 20/32/48/64 across; 2D: 50/80/120/160 across). Individual liquid regions, emitters, and bodies can override their own detail independently."),
        particles_across: int("Particles along longest side", "Resolution", 40)
            .when("detail", &DETAIL_LEVELS[4..5])
            .help("Number of baseline particles spanning the longest active domain box side (clamped to 4–512). Δx = L_max / N; particle count scales as N² in 2D and N³ in 3D."),
        dx: num("Particle spacing Δx", "Resolution", "m", 0.025)
            .when("detail", &DETAIL_LEVELS[5..6])
            .help("Explicit baseline particle spacing Δx [m] for domain walls and inherited liquid/inlet components. Smaller Δx captures finer splashes and thin jets at higher computational cost."),
        h_ratio: num("Smoothing length ratio h / Δx", "Resolution", "-", 1.3)
            .help("Ratio of SPH smoothing length h to particle spacing Δx (support radius R = 2h, clamped to 1.05–2.0). Default 1.3 balances sharp free-surface features with smooth pressure gradients; higher values increase kernel overlap and cost."),
        boundary_layers: int("Wall boundary layers", "Resolution", 3)
            .help("Thickness (in Δx layers, 1–4) of static dummy-particle shells along solid container walls. Use 3 layers (default) so kernel support R = 2h is fully populated and fluid particles cannot tunnel through walls."),
        solver: choice("Pressure solver", "Solver", SOLVERS, SOLVERS[0])
            .help("Incompressibility algorithm: DFSPH (Bender & Koschier 2017) enforces constant density and zero divergence iteratively for large CFL timesteps without acoustic pressure ringing; δ-WCSPH (Molteni & Colagrossi 2009) uses a Tait equation of state with density diffusion."),
        kernel: choice("Smoothing kernel", "Solver", KERNELS, KERNELS[0])
            .help("Compact-support smoothing kernel (R = 2h): Wendland C2 (Dehnen & Aly 2012) avoids tensile pairing instability on high-resolution grids; Cubic spline (Monaghan 1992) is the classic M4 B-spline kernel."),
        fluid: choice("Fluid preset", "Fluid", FLUIDS, FLUIDS[0])
            .help("Open-literature thermophysical fluid preset setting rest density ρ₀, kinematic viscosity ν, thermal conductivity k, specific heat c_p, and thermal expansion β. Choose 'Custom' to enter properties directly."),
        rho: num("Rest density ρ₀", "Fluid", "kg/m³", 998.2)
            .when("fluid", &FLUIDS[6..])
            .help("Reference liquid mass density ρ₀ at rest. Each fluid particle carries mass m_i = ρ₀·Δx_i^d."),
        nu: num("Kinematic viscosity ν", "Fluid", "m²/s", 1.004e-6)
            .when("fluid", &FLUIDS[6..])
            .help("Newtonian kinematic viscosity ν = μ / ρ₀ used in Morris/Cleary laminar shear stresses and viscous dissipation heating."),
        k: num("Thermal conductivity k", "Fluid", "W/(m·K)", 0.598)
            .when("fluid", &FLUIDS[6..])
            .help("Liquid thermal conductivity k used in Cleary–Monaghan (1999) particle-to-particle and wall heat conduction."),
        cp: num("Specific heat c_p", "Fluid", "J/(kg·K)", 4184.0)
            .when("fluid", &FLUIDS[6..])
            .help("Isobaric specific heat capacity c_p governing fluid temperature rise dT/dt = (q_cond + q_visc) / c_p."),
        beta: num("Thermal expansion β", "Fluid", "1/K", 2.07e-4)
            .when("fluid", &FLUIDS[6..])
            .help("Volumetric thermal expansion coefficient β used in Boussinesq buoyancy acceleration −β·(T − T₀)·g."),
        rheology: choice("Rheology", "Fluid", RHEOLOGIES, RHEOLOGIES[0])
            .help("Constitutive viscosity model: Newtonian uses constant ν; Carreau-Yasuda models shear-thinning or shear-thickening liquids from the local strain-rate tensor."),
        cy_nu0: num("Zero-shear viscosity ν₀", "Fluid", "m²/s", 1.0e-3)
            .when("rheology", &RHEOLOGIES[1..])
            .help("Low-shear-rate plateau kinematic viscosity ν₀ in the Carreau-Yasuda model."),
        cy_nu_inf: num("Infinite-shear viscosity ν_∞", "Fluid", "m²/s", 1.0e-5)
            .when("rheology", &RHEOLOGIES[1..])
            .help("High-shear-rate plateau kinematic viscosity ν_∞ in the Carreau-Yasuda model."),
        cy_lambda: num("Carreau relaxation time λ", "Fluid", "s", 0.5)
            .when("rheology", &RHEOLOGIES[1..])
            .help("Characteristic relaxation time λ setting the critical shear rate 1/λ for the onset of shear thinning/thickening."),
        cy_n: num("Power-law index n", "Fluid", "-", 0.5)
            .when("rheology", &RHEOLOGIES[1..])
            .help("Power-law exponent n: n < 1 is shear-thinning (pseudoplastic), n = 1 is Newtonian, n > 1 is shear-thickening."),
        cy_a: num("Yasuda transition parameter a", "Fluid", "-", 2.0)
            .when("rheology", &RHEOLOGIES[1..])
            .help("Yasuda transition sharpness parameter a controlling the knee between the ν₀ plateau and the power-law region (a = 2 recovers Carreau)."),
        surface_tension: num("Surface tension σ (0: off)", "Surface", "N/m", 0.0728)
            .help("Physical liquid-gas surface tension σ [N/m] applied via Continuum Surface Force (Brackbill et al. 1992) with Bonet & Lok (1999) renormalized curvature (Young–Laplace Δp = σ/R in 2D, 2σ/R in 3D). Set to 0 to disable surface tension and capillary timestep limits."),
        contact_angle: num("Wall contact angle θ_w", "Surface", "deg", 90.0)
            .help("Equilibrium liquid-wall contact angle θ_w [deg]: < 90° is hydrophilic (wetting/attraction), 90° is neutral, > 90° is hydrophobic (repulsion). Active when σ > 0."),
        thermal: boolean("Thermal energy & conduction", "Thermal", false)
            .help("Enable Lagrangian temperature transport, Cleary–Monaghan (1999) conduction, viscous dissipation heating, and two-way heat exchange with wired thermal walls."),
        t0("T0"): num("Reference temperature T₀", "Thermal", "K", 293.15)
            .help("Reference liquid temperature T₀ [K] used as the Boussinesq buoyancy datum and default fluid temperature when thermal transport is off."),
        buoyancy: boolean("Boussinesq buoyancy", "Thermal", true)
            .when("thermal", &["true"])
            .help("Apply thermal buoyancy body force −β·(T − T₀)·g along the active gravity vector."),
        gravity: boolean("Apply gravity from Run Setup", "Forces", true)
            .help("Include the global gravity vector configured in Run Setup on all fluid particles (and orient the Open top face opposing gravity)."),
        dfsph_tol: num("Incompressibility tolerance", "Numerics", "-", 1e-4)
            .when("solver", &SOLVERS[0..1])
            .help("Relative density-error convergence tolerance (clamped to 1e-6–1e-2) for both DFSPH constant-density and divergence-free pressure iterations. Smaller values tighten volume conservation at more iterations per step."),
        c0: num("Artificial speed of sound c₀ (0: auto)", "Numerics", "m/s", 0.0)
            .help("Acoustic wave speed c₀ [m/s] for the δ-WCSPH Tait equation of state and artificial viscosity scaling. 0 automatically selects ~15·√(g·L) clamped to 10–1500 m/s for < 1% compressibility."),
        delta_sph: num("δ-SPH density diffusion δ", "Numerics", "-", 0.1)
            .when("solver", &SOLVERS[1..])
            .help("Molteni & Colagrossi (2009) density-diffusion coefficient δ (typically 0.05–0.2) that damps high-frequency acoustic pressure oscillations in WCSPH."),
        xsph: num("XSPH velocity smoothing ε", "Numerics", "-", 0.05)
            .help("Monaghan XSPH position-drift smoothing factor ε (0–0.5). Small values (0.02–0.08) keep particles orderly during violent free-surface impacts without artificially damping bulk momentum."),
        alpha_visc: num("Monaghan artificial viscosity α", "Numerics", "-", 0.02)
            .help("Approaching-pair artificial viscosity α (0: off) to stabilize violent free-surface impacts and shock-like splashes; set to 0 for low-Re laminar benchmarks."),
        cfl: num("CFL number", "Numerics", "-", 0.4)
            .help("Courant–Friedrichs–Lewy safety factor (0.05–0.9) limiting adaptive substep size Δt ≤ CFL·Δx_min / v_max alongside acceleration, viscous, capillary, thermal, and acoustic limits."),
        max_particles: int("Maximum fluid particle budget", "Numerics", 120_000)
            .help("Hard cap on total active fluid particles (initial regions plus emitters) in this domain to bound RAM and runtime."),
        output_detail: choice("Field / surface grid detail", "Output", OUTPUT_DETAILS, OUTPUT_DETAILS[0])
            .help("Controls how finely SPH particle fields are splatted onto the 2D slice and 3D volume/isosurface grids for visualization: Auto scales grid resolution to particle spacing Δx; Custom lets you set pixel/voxel counts directly."),
        frame_px: int("Output slice resolution", "Output", 120)
            .when("output_detail", &OUTPUT_DETAILS[1..2])
            .help("Number of pixels along the longest edge of the exported 2D slice field (clamped to 24–512)."),
        vol_cells: int("3D volume voxel resolution", "Output", 48)
            .when("dim", &DIMS[1..])
            .when("output_detail", &OUTPUT_DETAILS[1..2])
            .help("Number of voxels along the longest edge of the exported 3D volume/free-surface grid (clamped to 12–192). Higher values sharpen 3D liquid surfaces at higher memory and splatting cost."),
        particle_stride: int("Stored particle stride (1 = all)", "Output", 1)
            .help("Decimation stride for stored particle visualization frames (1 stores every particle; 2 stores every 2nd particle, etc., clamped to 1–64). Does not affect physics accuracy."),
        viz_max_particles: int("Max stored particles / frame", "Output", 100_000)
            .help("Maximum number of fluid particles recorded per visualization frame (clamped to 1,000–500,000); automatic striding applies if active particles exceed this limit."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `sph_liquid`.
    pub struct SphLiquidParams {
        source: choice("Region shape", "Shape", LIQUID_SOURCES, LIQUID_SOURCES[0])
            .help("Geometric volume used to seed initial liquid particles: primitive box, sphere/circle, cylinder, or a bound CAD/mesh Geometry Asset."),
        center: vec3("Center", "Shape", "m", [0.2, 0.3, 0.3])
            .help("World-space center of the primitive liquid region (ignored when Region shape = Geometry asset, which uses the asset coordinates directly)."),
        size: vec3("Box size", "Shape", "m", [0.35, 0.55, 0.55])
            .when("source", &LIQUID_SOURCES[0..1])
            .help("Full side lengths [Lx, Ly, Lz] of the rectangular liquid block."),
        radius: num("Radius", "Shape", "m", 0.15)
            .when("source", &LIQUID_SOURCES[1..3])
            .help("Radius of the spherical/circular droplet or cylindrical liquid column."),
        height: num("Cylinder height (y/z axis)", "Shape", "m", 0.30)
            .when("source", &LIQUID_SOURCES[2..3])
            .help("Axial height of the cylindrical liquid column along the solver vertical axis."),
        detail: choice("Particle detail", "Detail", REGION_DETAIL_LEVELS, REGION_DETAIL_LEVELS[0])
            .help("Independent particle resolution for this liquid region: 'Inherit from domain' matches the parent domain Δx; presets or custom modes override local spacing Δx_local (bounded to 0.25×–2.0× domain Δx) with exact per-particle mass m = ρ₀·Δx_local^d."),
        particles_across: int("Particles along longest side", "Detail", 24)
            .when("detail", &REGION_DETAIL_LEVELS[5..6])
            .help("Number of particles across the longest span of this liquid region (clamped to 2–512 and bounded to 0.25×–2.0× domain Δx)."),
        dx: num("Particle spacing Δx", "Detail", "m", 0.025)
            .when("detail", &REGION_DETAIL_LEVELS[6..7])
            .help("Explicit particle spacing Δx_local [m] for this liquid region (bounded to 0.25×–2.0× domain Δx for stability)."),
        packing: choice("Initial particle packing", "Detail", PACKING_MODES, PACKING_MODES[0])
            .help("Initial particle arrangement: Cartesian lattice aligns particles on orthogonal rows; Staggered applies alternating half-cell shifts (triangular/HCP-like) to suppress grid-aligned shear artifacts while preserving exact volume; Jittered adds deterministic ±0.15·Δx offsets for anti-aliasing."),
        vel0: vec3("Initial velocity", "State", "m/s", [0.0, 0.0, 0.0])
            .help("Uniform initial velocity vector [vx, vy, vz] assigned to all particles seeded by this region."),
        t0("T0"): num("Initial temperature", "State", "K", 293.15)
            .help("Initial liquid temperature T₀ [K] for particles in this region (active when Thermal energy & conduction is enabled on the domain)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `sph_body`.
    pub struct SphBodyParams {
        source: choice("Geometry source", "Geometry", BODY_SOURCES, BODY_SOURCES[0])
            .help("Source of the solid boundary mesh: 'Wired body' extracts geometry and 6-DOF motion from the connected Chrono rigid body; 'Geometry asset' samples a bound CAD/mesh asset (static if unwired, or moving with a wired body)."),
        shape: choice("Fallback shape (unwired / no asset)", "Geometry", BODY_SHAPES, BODY_SHAPES[1])
            .help("Primitive solid shape used when no Chrono body visual mesh or Geometry Asset is attached."),
        pos: vec3("Position (if unwired)", "Geometry", "m", [0.5, 0.3, 0.3])
            .help("Fixed world-space center of the fallback primitive body when 'body' is not wired (ignored when Geometry source = Geometry asset, which uses asset coordinates directly)."),
        rot: vec3("Orientation Euler deg (if unwired)", "Geometry", "deg", [0.0, 0.0, 0.0])
            .help("Fixed XYZ Euler orientation [deg] of the fallback primitive body when 'body' is not wired (ignored when Geometry source = Geometry asset)."),
        size: vec3("Box size (fallback)", "Geometry", "m", [0.16, 0.16, 0.16])
            .when("shape", &BODY_SHAPES[0..1])
            .help("Full side lengths [Lx, Ly, Lz] of the fallback box obstacle."),
        radius: num("Radius (fallback)", "Geometry", "m", 0.08)
            .when("shape", &BODY_SHAPES[1..])
            .help("Radius of the fallback sphere or cylinder obstacle."),
        height: num("Cylinder height (fallback)", "Geometry", "m", 0.20)
            .when("shape", &BODY_SHAPES[2..])
            .help("Axial height of the fallback cylinder obstacle."),
        detail: choice("Boundary sampling detail", "Detail", BODY_DETAIL_LEVELS, BODY_DETAIL_LEVELS[0])
            .help("Independent boundary particle resolution on this solid: 'Match domain' samples at domain Δx; finer settings (1.5×, 2.0×, or custom) sample sub-Δx particles to capture sharp CAD edges, thin walls, or gear teeth. Multi-layer shells use exact geometric volume mass ψ_b = ρ₀·Δx_b^d covering kernel support 2h; single-layer shells apply Akinci (2012) surface normalization."),
        surface_detail: num("Boundary sampling factor (× domain)", "Detail", "-", 1.5)
            .when("detail", &BODY_DETAIL_LEVELS[4..5])
            .help("Boundary sampling density multiplier relative to domain spacing (Δx_b = Δx / factor, clamped to 0.5–2.5). Values > 1 refine curved surfaces and thin features."),
        dx: num("Boundary particle spacing Δx", "Detail", "m", 0.015)
            .when("detail", &BODY_DETAIL_LEVELS[5..6])
            .help("Explicit boundary particle spacing Δx_b [m] for this immersed solid (bounded to 0.4×–2.0× domain Δx)."),
        boundary_layers: int("Boundary shell layers", "Detail", 3)
            .help("Inward thickness (in Δx_b layers, 1–4) of dummy boundary particles sampled inside the solid surface. Use 3 layers for solid walls, or 1–2 layers for very thin blades/plates."),
        loads: boolean("Apply fluid forces & torques to body", "Coupling", true)
            .help("Feed equal-and-opposite hydrodynamic pressure, viscous, and wetting forces and torques back to the wired Chrono rigid body (two-way FSI). Disable for one-way kinematic stirring."),
        heat: choice("Wall thermal model", "Thermal", BODY_HEATS, BODY_HEATS[0])
            .help("Thermal boundary condition on the solid surface: Adiabatic transfers zero heat; Resolved conducts heat between fluid particles and either the prescribed T_wall(t) or a wired Thermal network node."),
        t_wall("T_wall"): func("Wall temperature", "Thermal", "t [s]", "T [K]", FnSpec::Const { v: 350.0 })
            .when("heat", &BODY_HEATS[1..])
            .help("Prescribed solid wall temperature T_wall(t) [K] when the 'heat' port is not wired to a Thermal network node."),
        h_wall: num("Wall thermal conductance multiplier", "Thermal", "-", 1.0)
            .when("heat", &BODY_HEATS[1..])
            .help("Dimensionless multiplier scaling the effective fluid-wall thermal conductivity k_eff = h_wall·k (1.0 = matched fluid conduction; > 1 models enhanced convective/turbulent wall heat transfer)."),
        adhesion: num("Wall wetting adhesion scale", "Surface", "-", 1.0)
            .help("Multiplier on Akinci (2013) wall wetting/adhesion force for this body (0 disables wetting on this solid; 1 uses the domain contact angle θ_w)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `sph_inlet`.
    pub struct SphInletParams {
        opening: choice("Opening shape", "Nozzle", INLET_OPENINGS, INLET_OPENINGS[0])
            .help("Cross-sectional shape of the fluid emitter nozzle (Rectangle or Circle)."),
        pos: vec3("Nozzle center", "Nozzle", "m", [0.1, 0.6, 0.3])
            .help("World-space center of the nozzle exit plane where new particle layers are spawned."),
        dir: vec3("Inflow direction", "Nozzle", "-", [1.0, 0.0, 0.0])
            .help("Unit or non-zero vector pointing in the jet discharge direction (normalized automatically)."),
        size_a: num("Width a", "Nozzle", "m", 0.06)
            .when("opening", &INLET_OPENINGS[0..1])
            .help("First transverse width of the rectangular nozzle opening."),
        size_b: num("Height b (3D)", "Nozzle", "m", 0.06)
            .when("opening", &INLET_OPENINGS[0..1])
            .help("Second transverse height of the rectangular nozzle opening (used in 3D domains)."),
        radius: num("Nozzle radius", "Nozzle", "m", 0.04)
            .when("opening", &INLET_OPENINGS[1..])
            .help("Radius of the circular nozzle opening."),
        detail: choice("Particle detail", "Detail", REGION_DETAIL_LEVELS, REGION_DETAIL_LEVELS[0])
            .help("Independent particle resolution emitted by this nozzle: 'Inherit from domain' uses domain Δx; presets or custom modes override emitted spacing Δx_nozzle (bounded to 0.25×–2.0× domain Δx) with exact per-particle mass m = ρ₀·Δx_nozzle^d."),
        particles_across: int("Particles across nozzle", "Detail", 8)
            .when("detail", &REGION_DETAIL_LEVELS[5..6])
            .help("Number of emitted particles spanning the nozzle width or diameter (clamped to 2–512 and bounded to 0.25×–2.0× domain Δx)."),
        dx: num("Particle spacing Δx", "Detail", "m", 0.015)
            .when("detail", &REGION_DETAIL_LEVELS[6..7])
            .help("Explicit emitted particle spacing Δx_nozzle [m] for this nozzle (bounded to 0.25×–2.0× domain Δx for stability)."),
        packing: choice("Nozzle particle pattern", "Detail", PACKING_MODES, PACKING_MODES[0])
            .help("Arrangement of particles across each emitted layer: Cartesian aligns layers in rows; Staggered alternates half-cell shifts between layers to avoid streaky jets; Jittered adds deterministic ±0.15·Δx offsets for natural spray breakup."),
        layer_spacing: num("Streamwise emission spacing (× Δx)", "Detail", "-", 1.0)
            .help("Streamwise distance between consecutive emitted layers as a multiple of emitter Δx (clamped to 0.6–1.5). Default 1.0 matches rest density; slightly smaller values produce denser jets, larger values sparser streams."),
        speed: func("Jet speed u(t)", "Flow", "t [s]", "u [m/s]", FnSpec::Const { v: 2.0 })
            .help("Time-varying discharge speed u(t) [m/s] along the inflow direction (also controllable live during simulation)."),
        temp("T"): func("Inflow temperature T(t)", "Thermal", "t [s]", "T [K]", FnSpec::Const { v: 293.15 })
            .help("Temperature T(t) [K] of newly emitted fluid particles when thermal transport is enabled on the domain."),
        p_amb: num("Ambient pressure (liquid interface)", "Flow", "Pa", 101_325.0)
            .help("Reference ambient pressure [Pa abs] added to sampled local SPH gauge pressure when feeding back-pressure to a wired 'liquid' hydraulic network interface."),
        t_start: num("Start time", "Schedule", "s", 0.0)
            .help("Simulation time t_start [s] when particle emission begins."),
        t_end: num("End time", "Schedule", "s", 10.0)
            .help("Simulation time t_end [s] when particle emission stops."),
        max_particles: int("Emitter particle limit", "Schedule", 25_000)
            .help("Maximum cumulative number of particles this emitter may spawn (also bounded by the parent domain's Maximum fluid particle budget)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `sph_probe`.
    pub struct SphProbeParams {
        pos: vec3("Probe position", "Location", "m", [0.5, 0.2, 0.3])
            .help("World-space coordinates [x, y, z] where the Eulerian flow probe evaluates fluid velocity, pressure, fill fraction φ, and temperature."),
        radius_scale: num("Sampling kernel scale (× h)", "Detail", "-", 1.0)
            .help("Multiplier on the domain smoothing length h used for probe Shepard interpolation (clamped to 0.5–3.0). Values < 1 sharpen local peak detection; values > 1 smooth noisy splashes and pressure spikes."),
    }
}

pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: "sph_domain",
            name: "SPH Fluid Domain",
            dim: Dim::D3,
            cat: Cat::Cfd,
            also: &[Dim::D2],
            icon: "sph_domain",
            chrono: "Pure-Rust multi-core SPH (DFSPH & δ-WCSPH)",
            description: "Lagrangian Smoothed Particle Hydrodynamics (SPH) free-surface liquid solver with DFSPH incompressibility, δ-WCSPH Tait compressibility, CSF surface tension and Akinci wall wetting, thermal conduction/buoyancy, and two-way rigid-body FSI.",
            interfaces: vec![interface("objects", Domain::Fluid, true, Side::Bottom)],
            params: SphDomainParams::param_defs(),
        },
        CompDef {
            kind: "sph_liquid",
            name: "SPH Liquid Region",
            dim: Dim::D3,
            cat: Cat::Cfd,
            also: &[Dim::D2],
            icon: "sph_liquid",
            chrono: "Initial SPH fluid particle volume",
            description: "Seeds initial SPH liquid particles inside a box, sphere/circle, cylinder, or Geometry Asset with independent per-region detail and lattice packing.",
            interfaces: vec![fluid_if("domain", Side::Top), interface("liquid", Domain::Liquid, false, Side::Left)],
            params: SphLiquidParams::param_defs(),
        },
        CompDef {
            kind: "sph_body",
            name: "SPH Immersed Body",
            dim: Dim::D3,
            cat: Cat::Cfd,
            also: &[Dim::D2],
            icon: "sph_body",
            chrono: "Two-way rigid-body FSI (Akinci 2012 boundary particles)",
            description: "Couples a rigid body or CAD/mesh asset to an SPH fluid domain with independent boundary sampling detail, two-way pressure/viscous/wetting forces, torques, and optional wall thermal conduction.",
            interfaces: vec![
                fluid_if("domain", Side::Top),
                interface("body", Domain::Mech, false, Side::Left),
                interface("heat", Domain::Heat, false, Side::Right),
            ],
            params: SphBodyParams::param_defs(),
        },
        CompDef {
            kind: "sph_inlet",
            name: "SPH Fluid Emitter",
            dim: Dim::D3,
            cat: Cat::Cfd,
            also: &[Dim::D2],
            icon: "sph_inlet",
            chrono: "Continuous SPH nozzle / inflow emitter",
            description: "Continuously emits SPH liquid particles from a rectangle or circle nozzle at prescribed speed u(t) and temperature T(t) with independent nozzle particle detail.",
            interfaces: vec![fluid_if("domain", Side::Top), interface("liquid", Domain::Liquid, false, Side::Left)],
            params: SphInletParams::param_defs(),
        },
        CompDef {
            kind: "sph_probe",
            name: "SPH Flow Probe",
            dim: Dim::D3,
            cat: Cat::Cfd,
            also: &[Dim::D2],
            icon: "sph_probe",
            chrono: "Shepard-interpolated SPH point sensor",
            description: "Samples velocity, speed, pressure, temperature, density, and fill fraction φ at a fixed spatial location using Shepard-normalized SPH kernel interpolation.",
            interfaces: vec![fluid_if("domain", Side::Top), interface("liquid", Domain::Liquid, false, Side::Left)],
            params: SphProbeParams::param_defs(),
        },
    ]
}

/// Per-attribute help overrides for the SPH domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for the SPH domain.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    let n = notes(kind);
    (!n.is_empty()).then_some(n)
}

pub fn notes(kind: &str) -> &'static str {
    match kind {
        "sph_domain" => {
            "Multi-core Lagrangian Smoothed Particle Hydrodynamics (SPH) fluid solver.\n\n\
            - **Level of Detail (LOD)**: Choose a domain resolution preset (`Draft` / `Standard` / `Fine` / `Ultra`), particles along the longest side, or explicit Δx, plus `h / Δx`, wall layer count, DFSPH tolerance, and output slice/voxel/particle decimation. Each wired liquid region, emitter, immersed body, and probe can override its own particle detail independently.\n\
            - **Solvers**: DFSPH (Bender & Koschier 2017) solves constant-density and divergence-free pressure systems for large CFL timesteps without acoustic pressure ringing; δ-WCSPH (Molteni & Colagrossi 2009) integrates the Tait equation of state with density diffusion.\n\
            - **Boundaries & FSI**: Solid walls and immersed rigid bodies carry Akinci (2012) dummy volume particles with Adami (2012) pressure mirroring and no-slip tangent velocity extrapolation, feeding exact equal-and-opposite hydrodynamic forces and torques back to coupled Chrono bodies.\n\
            - **Surface Tension & Wetting**: Continuum Surface Force (Brackbill et al. 1992) with Bonet & Lok (1999) renormalized curvature scaled to physical surface tension σ [N/m] (Young–Laplace Δp = σ/R in 2D, 2σ/R in 3D) and Akinci (2013) wall wetting for contact angle θ_w, plus per-particle splash/spray fraction for visualization.\n\
            - **Thermal SPH**: Cleary & Monaghan (1999) conduction, viscous dissipation heating, Boussinesq buoyancy −g·β·(T − T₀), and two-way heat transfer with wired Thermal nodes."
        }
        "sph_liquid" => {
            "Initial liquid volume with independent per-region particle detail (`Inherit from domain`, presets, particles across, or explicit Δx with exact per-particle mass) and Cartesian, Staggered, or Jittered packing. Wire its `domain` port to an `sph_domain`."
        }
        "sph_body" => {
            "Immersed rigid body coupled to an SPH fluid domain with independent boundary sampling detail (sub-Δx Akinci 2012 normalized boundary volumes and configurable shell layers). Wire `body` to a Chrono rigid body for automatic geometry extraction and 2-way 6-DOF hydrodynamic forces/torques, and optionally `heat` to a Thermal network node."
        }
        "sph_inlet" => {
            "Continuous SPH fluid emitter with independent nozzle particle detail, Cartesian/Staggered/Jittered patterns, and configurable streamwise layer spacing, bounded by particle budgets."
        }
        "sph_probe" => {
            "Eulerian point sensor evaluating Shepard-normalized SPH field quantities (velocity, pressure, temperature, density, fill fraction φ) with an adjustable kernel sampling radius scale."
        }
        _ => "",
    }
}
