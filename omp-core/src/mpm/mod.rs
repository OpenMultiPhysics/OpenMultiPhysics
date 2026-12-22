//! Moving Least Squares Material Point Method (`mpm_domain`) definitions, validation, and
//! two-way Chrono rigid-body co-simulation runtime.
//!
//! Powered by the standalone CubeCL `0.11.4` `omp-mpm` GPU engine (`wgpu` Metal/Vulkan/DX12 + CUDA)
//! with an automatic pure-Rust Rayon `f64` fallback. Formulations follow open peer-reviewed
//! literature:
//! - Hu et al. (2018), *A Moving Least Squares Material Point Method with Displacement
//!   Discontinuity and Two-Way Rigid Body Coupling* (ACM Trans. Graph. 37(4), SIGGRAPH).
//! - Klar et al. (2016), *Drucker–Prager Elastoplasticity for Sand Animation*
//!   (ACM Trans. Graph. 35(4), SIGGRAPH).
//! - Stomakhin et al. (2013), *A Material Point Method for Snow Simulation*
//!   (ACM Trans. Graph. 32(4), SIGGRAPH).

pub mod link;
pub mod named_links;

pub use ::mpm::{cpu, materials, protocol};
pub use named_links::{named_body_links, unmatched_body_link_warnings};

use crate::comp_def::{Cat, CompDef, Dim, Domain, Side, interface};
use crate::issue::Issue;
use crate::model::{Component, Project, StudyKind};
use crate::params::P;

/// Component kind identifier for the MLS-MPM continuum domain.
pub const KIND: &str = "mpm_domain";

/// Supported constitutive material presets.
pub const MATERIALS: &[&str] =
    &["Sand (Drucker-Prager)", "Snow (Compaction)", "Soft Solid (Neo-Hookean)", "Viscous Continuum"];

/// Supported execution backend selections.
pub const BACKENDS: &[&str] = &["Auto (GPU)", "GPU", "CPU"];

/// Supported grid momentum time-integration modes.
pub const SOLVER_MODES: &[&str] = &["Explicit", "Implicit"];

/// Result channels emitted by `mpm_domain`: `(name, unit)`.
pub const CHANNELS: &[(&str, &str)] = &[
    ("particle_count", "-"),
    ("total_mass", "kg"),
    ("kinetic_energy", "J"),
    ("com_x", "m"),
    ("com_y", "m"),
    ("com_z", "m"),
    ("max_speed", "m/s"),
    ("rigid_fx", "N"),
    ("rigid_fy", "N"),
    ("rigid_fz", "N"),
    ("min_x", "m"),
    ("max_x", "m"),
    ("min_y", "m"),
    ("max_y", "m"),
    ("min_z", "m"),
    ("max_z", "m"),
    ("rigid_tx", "N·m"),
    ("rigid_ty", "N·m"),
    ("rigid_tz", "N·m"),
    ("sub_steps", "-"),
    ("mean_pressure", "Pa"),
    ("max_plastic_strain", "-"),
    ("mean_density", "kg/m³"),
    ("dissipation_power", "W"),
    ("temperature", "K"),
];

/// Returns `true` if `kind` belongs to the `mpm` module.
pub fn is_mpm(kind: &str) -> bool {
    kind == KIND
}

/// Result channels `(name, unit)` for a component kind in this module.
pub fn channel_names(kind: &str) -> &'static [(&'static str, &'static str)] {
    if kind == KIND { CHANNELS } else { &[] }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mpm_domain`.
    pub struct MpmDomainParams {
        material: choice("Material", "Material", MATERIALS, MATERIALS[0])
            .help("Constitutive model: Sand (Klar 2016 Drucker–Prager), Snow (Stomakhin 2013 compaction hardening), Soft Solid (compressible Neo-Hookean), or Viscous Continuum (Tait EOS + Newtonian shear)."),
        box_min: vec3("Domain box min", "Domain", "m", [0.0, 0.0, 0.0])
            .help("Lower corner (x, y, z) [m] of the Eulerian background MPM domain bounding box in world coordinates."),
        box_max: vec3("Domain box max", "Domain", "m", [1.0, 1.0, 0.8])
            .help("Upper corner (x, y, z) [m] of the Eulerian background MPM domain bounding box in world coordinates (must exceed box_min along each axis)."),
        dx: num("Grid cell spacing Δx", "Domain", "m", 0.04)
            .help("Uniform Eulerian background grid cell spacing Δx [m] (> 0); finer spacing improves resolution but grows node count as 1/Δx³ and tightens the explicit CFL step."),
        rho: num("Rest density ρ₀", "Material", "kg/m³", 1800.0),
        young: num("Young's modulus E", "Material", "Pa", 5.0e5)
            .help("Young's modulus E [Pa] (> 0) controlling elastic stiffness (Lamé parameters λ, μ) and elastic wave speed."),
        nu: num("Poisson's ratio ν", "Material", "-", 0.25)
            .help("Poisson's ratio ν [-] in [0, 0.499) controlling the ratio of volumetric to shear stiffness."),
        friction_angle: num("Friction angle φ", "Material", "deg", 30.0)
            .help("Drucker–Prager internal friction angle φ [deg] (used by Sand)."),
        hardening: num("Compaction hardening ξ", "Material", "-", 10.0)
            .help("Exponential compaction hardening exponent ξ [-] (used by Snow)."),
        viscosity: num("Dynamic viscosity μ", "Material", "Pa·s", 1.0)
            .when("material", &MATERIALS[3..4])
            .help("Dynamic shear viscosity μ [Pa·s] (≥ 0) for the Newtonian deviatoric stress in Viscous Continuum mode."),
        wall_friction: num("Domain floor friction μ_w (−1: auto)", "Boundary", "-", -1.0)
            .help("Coulomb friction coefficient on the gravity floor boundary (−1 selects interface friction tan(0.6 φ) for Sand, 0.2 for Snow, 0 for Soft Solid / Viscous)."),
        side_wall_friction: num("Side/top wall friction μ_s (−1: auto)", "Boundary", "-", -1.0)
            .help("Coulomb friction coefficient on lateral and top domain box walls (−1 uses smooth free-slip 0 when wall_friction < 0 auto mode, or matches explicit wall_friction ≥ 0)."),
        seed_min: vec3("Seed box min", "Initial State", "m", [0.35, 0.35, 0.0])
            .help("Lower corner (x, y, z) [m] of the initial particle-seeding box in world coordinates (must overlap the domain box)."),
        seed_max: vec3("Seed box max", "Initial State", "m", [0.65, 0.65, 0.30])
            .help("Upper corner (x, y, z) [m] of the initial particle-seeding box in world coordinates."),
        init_vel: vec3("Initial velocity", "Initial State", "m/s", [0.0, 0.0, 0.0])
            .help("Initial velocity vector (vx, vy, vz) [m/s] assigned to all seeded particles at t = 0."),
        ppc: int("Particles per cell", "Numerics", 8)
            .help("Number of material points seeded per background grid cell (≥ 1; default 8 = 2×2×2 per cell in 3D)."),
        cfl: num("CFL factor", "Numerics", "-", 0.4)
            .help("Courant–Friedrichs–Lewy safety factor in (0, 1] scaling the internal explicit sub-step Δt ≤ CFL·Δx / c_eff."),
        coupled_bodies: text("Coupled rigid bodies", "Coupling", "")
            .help("Semicolon-separated rigid body component names for two-way SDF momentum-exchange coupling."),
        temp_tc: num("Temperature coefficient α_T", "Thermal", "1/K", 0.0)
            .help("Linear thermal stiffness/yield coefficient α_T [1/K] applied as clamp(1 + α_T·(T − 293.15 K), 0.05, 10) when the optional 'heat' interface is wired (0 = temperature-independent)."),
        solver_mode: choice("Grid momentum solver", "Solver", SOLVER_MODES, SOLVER_MODES[0])
            .help("Explicit (CFL-limited) or Implicit backward-Euler linearized grid momentum solve (unconditionally stable for stiff elastomers at larger time steps)."),
        backend: choice("Compute backend", "Solver", BACKENDS, BACKENDS[0])
            .help("Compute execution target: Auto (GPU) uses the CubeCL omp-mpm GPU helper with automatic Rayon CPU fallback; GPU requires the GPU helper; CPU forces the in-process Rayon solver."),
    }
}

/// Library component definitions exported by `omp::mpm`.
pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: KIND,
        name: "MPM Continuum Domain",
        dim: Dim::D3,
        cat: Cat::Cfd,
        also: &[],
        icon: "mpm_domain",
        chrono: "CubeCL GPU / Rayon CPU MLS-MPM continuum solver",
        description: "3D Moving Least Squares Material Point Method (MLS-MPM / APIC) continuum solver supporting Drucker–Prager granular sand, compaction-hardening snow, compressible Neo-Hookean soft solids, weakly-compressible viscous continua, two-way rigid-body coupling, and optional thermal dissipation exchange via the 'heat' interface.",
        interfaces: vec![interface("heat", Domain::Heat, false, Side::Bottom)],
        params: MpmDomainParams::param_defs(),
    }]
}

/// Per-attribute help overrides for the MPM domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `mpm_domain`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if kind == KIND { Some(notes(kind)) } else { None }
}

/// Help notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        KIND => {
            "3D Moving Least Squares Material Point Method (MLS-MPM / APIC) continuum and granular solver.\n\n\
                 - Materials: Sand (Klar 2016 Hencky-strain Drucker–Prager), Snow (Stomakhin 2013 fixed-corotated compaction hardening), Soft Solid (compressible Neo-Hookean), and Viscous Continuum (Tait EOS + Newtonian deviatoric shear).\n\
                 - Two-way Chrono coupling: list semicolon-separated rigid body names in 'Coupled rigid bodies'. On each step, analytic or voxelized triangle-mesh signed-distance boundaries (sampled from SparseVoxelSdf) on the Eulerian grid transfer contact impulses back onto Chrono bodies via equal-and-opposite reaction forces and torques.\n\
                 - Grid momentum solver: 'Explicit' (default, CFL-limited) or 'Implicit' (linearized backward-Euler matrix-free PCG/Jacobi momentum solve for unconditional stability of stiff elastomers at larger time steps).\n\
                 - Optional thermal coupling: wiring the 'heat' interface to a lumped thermal node exports plastic, viscous, and contact/wall frictional dissipation power [W] ('dissipation_power') into the node and reads back node temperature [K] ('temperature'), scaling modulus and yield stress by clamp(1 + temp_tc·(T − 293.15 K), 0.05, 10) when temp_tc ≠ 0.\n\
                 - GPU acceleration: 'Auto (GPU)' and 'GPU' run on the standalone CubeCL `0.11.4` `omp-mpm` helper (Metal / Vulkan / DX12 / CUDA), with automatic Rayon CPU fallback in 'Auto (GPU)' mode when no GPU or helper binary is present."
        }
        _ => "",
    }
}

/// Validates all `mpm_domain` components in `p`.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let err = |out: &mut Vec<Issue>, c: &Component, msg: String| {
        out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
    };
    let warn = |out: &mut Vec<Issue>, c: &Component, msg: String| {
        out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
    };

    for c in p.components.iter().filter(|c| c.kind == KIND) {
        if p.study.kind != StudyKind::Transient {
            err(out, c, format!("MPM simulation requires a Transient study (got '{}')", p.study.kind.name()));
        }
        let pv = P { comp: c, project: p, case: 0 };
        let dx = pv.num("dx").unwrap_or(-1.0);
        if !(dx.is_finite() && dx > 0.0) {
            err(out, c, "grid cell spacing dx must be > 0 m".into());
        }
        if let Ok(rho) = pv.num("rho")
            && !(rho.is_finite() && rho > 0.0)
        {
            err(out, c, "density rho must be > 0 kg/m³".into());
        }
        if let Ok(young) = pv.num("young")
            && !(young.is_finite() && young > 0.0)
        {
            err(out, c, "Young's modulus must be > 0 Pa".into());
        }
        if let Ok(nu) = pv.num("nu")
            && !(nu.is_finite() && (0.0..0.499).contains(&nu))
        {
            err(out, c, "Poisson's ratio nu must lie in [0, 0.499)".into());
        }
        if let Ok(phi) = pv.num("friction_angle")
            && !(phi.is_finite() && (0.0..89.0).contains(&phi))
        {
            err(out, c, "friction_angle must lie in [0, 89) deg".into());
        }
        if let Ok(h) = pv.num("hardening")
            && !(h.is_finite() && h >= 0.0)
        {
            err(out, c, "hardening must be >= 0".into());
        }
        if let Ok(visc) = pv.num("viscosity")
            && !(visc.is_finite() && visc >= 0.0)
        {
            err(out, c, "viscosity must be finite and >= 0 Pa·s".into());
        }
        if let Ok(wf) = pv.num("wall_friction")
            && !wf.is_finite()
        {
            err(out, c, "wall_friction must be finite".into());
        }
        if let Ok(swf) = pv.num("side_wall_friction")
            && !swf.is_finite()
        {
            err(out, c, "side_wall_friction must be finite".into());
        }
        if let Ok(cfl) = pv.num("cfl")
            && !(cfl.is_finite() && cfl > 0.0 && cfl <= 1.0)
        {
            err(out, c, "CFL factor must lie in (0, 1]".into());
        }
        if let Ok(ppc) = pv.int("ppc")
            && ppc < 1
        {
            err(out, c, "particles per cell (ppc) must be >= 1".into());
        }
        if let Ok(tc) = pv.num("temp_tc")
            && !tc.is_finite()
        {
            err(out, c, "temperature coefficient temp_tc must be finite".into());
        }

        if let (Ok(bmin), Ok(bmax), Ok(smin), Ok(smax)) =
            (pv.vec3("box_min"), pv.vec3("box_max"), pv.vec3("seed_min"), pv.vec3("seed_max"))
        {
            for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                if bmax[k] <= bmin[k] {
                    err(out, c, format!("box_max[{ax}] must be > box_min[{ax}]"));
                }
                if smax[k] < smin[k] {
                    err(out, c, format!("seed_max[{ax}] must be >= seed_min[{ax}]"));
                }
                let lo = smin[k].max(bmin[k]);
                let hi = smax[k].min(bmax[k]);
                if hi <= lo {
                    err(out, c, format!("seed box has zero overlap with domain box along {ax}"));
                }
            }
            if dx > 0.0 {
                let mut n_nodes = 1usize;
                for k in 0..3 {
                    let nc = ((bmax[k] - bmin[k]) / dx).ceil().max(1.0) as usize + 7;
                    n_nodes = n_nodes.saturating_mul(nc);
                }
                if n_nodes > 50_000_000 {
                    err(out, c, format!("background grid exceeds 50M node cap ({n_nodes} nodes); increase dx"));
                } else if n_nodes > 4_000_000 {
                    warn(out, c, format!("fine background grid ({n_nodes} nodes) may use high memory / runtime"));
                }
            }
        }

        let coupled = pv.text("coupled_bodies");
        for raw in coupled.split(';') {
            let name = raw.trim();
            if name.is_empty() {
                continue;
            }
            if !p.components.iter().any(|o| o.name == name) {
                err(out, c, format!("coupled_bodies references unknown component '{name}'"));
            }
        }
    }
}
