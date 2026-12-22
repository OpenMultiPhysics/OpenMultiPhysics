//! Unified Vertex Block Descent (VBD / AVBD) GPU/CPU deformable bodies (`vbd_body`)
//! coupled two-way with Project Chrono rigid bodies.
//!
//! Dispatches graph-colored primal $3\times 3$ Newton-Raphson VBD sweeps over independent
//! vertex sets via `omp-vbd` (`CubeCL 0.11.4` `wgpu` Metal/Vulkan/DX12 + CUDA) or an in-process
//! `rayon` CPU fallback, supporting cloth sheets, Stable Neo-Hookean tetrahedral solids, and
//! elastic cables/rods with augmented penalty rigid-body contact and Coulomb friction.

pub mod link;

pub use ::vbd::{coloring, constraints, cpu, protocol};

use crate::comp_def::{Cat, CompDef, Dim, Domain, Side, interface};
use crate::issue::Issue;
use crate::model::{Project, StudyKind};
use crate::params::P;

use ::vbd::constraints::{BodyKind, PinMode};

/// Component kind identifier for Unified VBD deformable bodies.
pub const VBD_BODY: &str = "vbd_body";

pub const KINDS: &[&str] = &["Cloth Sheet", "Soft Tet Block", "Cable Rod"];
pub const PIN_MODES: &[&str] = &["Two Corners", "Top Edge", "Start End", "Both Ends", "None"];
pub const BACKENDS: &[&str] = &["Auto (GPU)", "GPU", "CPU"];

/// Result channels emitted by every `vbd_body` component.
pub const CHANNELS: &[(&str, &str)] = &[
    ("vertex_count", "-"),
    ("kinetic_energy", "J"),
    ("elastic_energy", "J"),
    ("com_x", "m"),
    ("com_y", "m"),
    ("com_z", "m"),
    ("max_disp", "m"),
    ("rigid_fx", "N"),
    ("rigid_fy", "N"),
    ("rigid_fz", "N"),
    ("min volume ratio", "-"),
    ("torque x", "N·m"),
    ("torque y", "N·m"),
    ("torque z", "N·m"),
    ("dissipation_power", "W"),
    ("temperature", "K"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VbdBackendChoice {
    Auto,
    Gpu,
    Cpu,
}

impl VbdBackendChoice {
    pub fn as_proto(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

pub fn parse_kind(raw: &str) -> Result<BodyKind, String> {
    match raw.trim() {
        "Cloth Sheet" => Ok(BodyKind::Cloth),
        "Soft Tet Block" => Ok(BodyKind::SoftTet),
        "Cable Rod" => Ok(BodyKind::CableRod),
        other => {
            Err(format!("unknown vbd_body kind '{other}' (expected 'Cloth Sheet', 'Soft Tet Block', or 'Cable Rod')"))
        }
    }
}

pub fn parse_pin_mode(raw: &str) -> Result<PinMode, String> {
    match raw.trim() {
        "Two Corners" => Ok(PinMode::TwoCorners),
        "Top Edge" => Ok(PinMode::TopEdge),
        "Start End" => Ok(PinMode::StartEnd),
        "Both Ends" => Ok(PinMode::BothEnds),
        "None" => Ok(PinMode::None),
        other => Err(format!(
            "unknown pin_mode '{other}' (expected 'Two Corners', 'Top Edge', 'Start End', 'Both Ends', or 'None')"
        )),
    }
}

pub fn parse_backend(raw: &str) -> Result<VbdBackendChoice, String> {
    match raw.trim() {
        "Auto (GPU)" | "" => Ok(VbdBackendChoice::Auto),
        "GPU" => Ok(VbdBackendChoice::Gpu),
        "CPU" => Ok(VbdBackendChoice::Cpu),
        other => Err(format!("unknown backend '{other}' (expected 'Auto (GPU)', 'GPU', or 'CPU')")),
    }
}

pub fn parse_coupled_bodies(raw: &str) -> Vec<String> {
    raw.split(';').map(str::trim).filter(|s| !s.is_empty()).map(ToString::to_string).collect()
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `vbd_body`.
    pub struct VbdBodyParams {
        kind: choice("Body kind", "Geometry", KINDS, "Cloth Sheet")
            .help("Deformable discretization: 'Cloth Sheet' (triangulated stretch + dihedral bend), 'Soft Tet Block' (Tet4 Stable Neo-Hookean solid), or 'Cable Rod' (1D stretch + curvature bend)."),
        dims: vec3("Dimensions [lx, ly, lz]", "Geometry", "m", [1.0, 1.0, 0.002])
            .help("Bounding dimensions [m]: [width, height, thickness] for Cloth Sheet, [lx, ly, lz] for Soft Tet Block, or [length, radius, axis (0=X, 1=Y, 2=Z)] for Cable Rod."),
        pos: vec3("Origin / center", "Geometry", "m", [0.0, 0.0, 1.0])
            .help("World-space center [m] for Cloth Sheet / Soft Tet Block, or start point [m] for Cable Rod."),
        nx: int("Subdivisions X", "Discretization", 8)
            .help("Number of subdivisions along X (or segments along Cable Rod)."),
        ny: int("Subdivisions Y", "Discretization", 8)
            .help("Number of subdivisions along Y (Cloth Sheet and Soft Tet Block)."),
        nz: int("Subdivisions Z", "Discretization", 1)
            .help("Number of subdivisions along Z (Soft Tet Block)."),
        rho: num("Mass density", "Material", "kg/m³", 400.0)
            .help("Volumetric mass density [kg/m³]."),
        young: num("Young's modulus", "Material", "Pa", 1.0e5)
            .help("Elastic Young's modulus E [Pa]."),
        nu: num("Poisson's ratio", "Material", "-", 0.3)
            .help("Poisson's ratio ν in [0, 0.5)."),
        bending: num("Bending stiffness", "Material", "N·m", 1.0e-3)
            .help("Flexural rigidity [N·m] for Cloth Sheet dihedral bending or Cable Rod curvature bending."),
        damping: num("Rayleigh damping factor", "Material", "-", 0.002)
            .help("Objective stiffness-proportional damping time scale [s] (zero drag on rigid-body translation/rotation)."),
        substeps: int("VBD substeps / step", "Solver", 4)
            .help("Number of implicit VBD substeps per co-simulation step dt."),
        iterations: int("VBD sweeps / substep", "Solver", 10)
            .help("Number of full graph-colored primal Newton-Raphson Gauss-Seidel sweeps per substep."),
        pin_mode: choice("Boundary pin mode", "Boundary", PIN_MODES, "Two Corners")
            .help("Kinematic boundary constraints applied at rest vertices."),
        friction: num("Floor Coulomb friction", "Contact", "-", 0.3)
            .help("Coulomb friction coefficient [-] against the horizontal floor plane z = floor_z."),
        floor_z: num("Floor elevation", "Contact", "m", 0.0)
            .help("Elevation z_floor [m] of the supporting half-space floor plane."),
        self_collision: boolean("Self-collision", "Contact", false)
            .help("Enable deterministic 3D spatial-hash self-collision and rod-to-rod contact with convex IRLS sliding friction."),
        contact_thickness: num("Contact thickness", "Contact", "m", 0.008)
            .help("Self-collision separation diameter [m] (broadphase spatial-hash cell size = 2 * contact_thickness)."),
        coupled_bodies: text("Coupled rigid bodies (;)", "Coupling", "")
            .help("Semicolon-separated names of Chrono rigid bodies for two-way contact and friction wrench coupling."),
        temp_tc: num("Temperature coefficient α_T", "Thermal", "1/K", 0.0)
            .help("Linear thermal stiffness coefficient α_T [1/K] scaling elastic stiffnesses by clamp(1 + α_T·(T − 293.15 K), 0.05, 10) when the optional 'heat' interface is wired (0 = temperature-independent)."),
        backend: choice("Compute backend", "Solver", BACKENDS, "Auto (GPU)")
            .help("'Auto (GPU)' prefers omp-vbd CubeCL GPU and falls back cleanly to CPU; 'GPU' requires omp-vbd GPU; 'CPU' uses in-process Rayon."),
    }
}

pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: VBD_BODY,
        name: "VBD Deformable Body (GPU)",
        dim: Dim::D3,
        cat: Cat::Flexible,
        also: &[Dim::D2, Dim::D1],
        icon: "🕸",
        chrono: "Unified Vertex Block Descent (omp-vbd CubeCL wgpu/CUDA + CPU Rayon) coupled to Chrono rigid bodies",
        description: "Primal graph-colored Vertex Block Descent (VBD / AVBD) solver for cloth/thin shells (membrane stretch + Discrete Shells bending), volumetric Stable Neo-Hookean tetrahedral solids, and elastic cable/rod structures. Executes atomic-free GPU color sweeps via omp-vbd (Metal/Vulkan/DX12/CUDA) or in-process Rayon CPU, with two-way penalty contact and Coulomb friction against named Chrono rigid bodies ('coupled_bodies') and optional thermal dissipation exchange via the 'heat' interface.",
        interfaces: vec![interface("heat", Domain::Heat, false, Side::Bottom)],
        params: VbdBodyParams::param_defs(),
    }]
}

/// Per-attribute help overrides for the VBD domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `vbd_body`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    match kind {
        VBD_BODY => Some(
            "Primal graph-colored Unified Vertex Block Descent (VBD / AVBD) solver for cloth/thin shells (membrane stretch + Discrete Shells bending), volumetric Stable Neo-Hookean tetrahedral solids, and elastic cables/rods. Executes atomic-free GPU color sweeps via omp-vbd (CubeCL wgpu Metal/Vulkan/DX12 + CUDA) or an in-process Rayon CPU fallback, with two-way penalty contact and smooth Coulomb friction against Chrono rigid bodies named in 'coupled_bodies'.\n\n\
- Substeps & sweeps: increase 'substeps' and 'iterations' for stiff materials or high-speed rigid impact; use objective Rayleigh 'damping' to settle oscillations without dragging rigid motion.\n\
- Optional thermal coupling: wiring the 'heat' interface to a lumped thermal node exports Rayleigh damping and contact friction dissipation power [W] ('dissipation_power') into the node and reads back node temperature [K] ('temperature'), scaling elastic stiffnesses by clamp(1 + temp_tc·(T − 293.15 K), 0.05, 10) when temp_tc ≠ 0.\n\
- Channels: vertex_count [-], kinetic_energy [J], elastic_energy [J], com_x / com_y / com_z [m], max_disp [m], rigid_fx / rigid_fy / rigid_fz [N], dissipation_power [W], temperature [K].",
        ),
        _ => None,
    }
}

/// Validates all `vbd_body` components in `p`.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| c.kind == VBD_BODY) {
        let pp = P { comp: c, project: p, case: 0 };
        let err = |out: &mut Vec<Issue>, msg: String| {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        };
        let warn = |out: &mut Vec<Issue>, msg: String| {
            out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
        };

        if p.study.kind != StudyKind::Transient {
            warn(
                out,
                format!(
                    "{}: VBD deformable body is only active in Transient studies (ignored in {:?})",
                    c.name, p.study.kind
                ),
            );
        }

        let kind_str = pp.choice("kind");
        let parsed_kind = parse_kind(&kind_str);
        if let Err(msg) = &parsed_kind {
            err(out, msg.clone());
        }
        if let Err(msg) = parse_pin_mode(&pp.choice("pin_mode")) {
            err(out, msg);
        }
        if let Err(msg) = parse_backend(&pp.choice("backend")) {
            err(out, msg);
        }

        match pp.vec3("dims") {
            Ok(d) => {
                if !d.iter().all(|v| v.is_finite()) {
                    err(out, "dims entries must be finite".into());
                } else if matches!(parsed_kind, Ok(BodyKind::CableRod)) {
                    if d[0] <= 0.0 || d[1] <= 0.0 {
                        err(out, "Cable Rod requires dims[0] (length) > 0 and dims[1] (radius) > 0 m".into());
                    }
                } else if d[0] <= 0.0 || d[1] <= 0.0 || d[2] <= 0.0 {
                    err(out, "all three dims components must be > 0 m".into());
                }
            }
            Err(e) => err(out, e),
        }

        match pp.vec3("pos") {
            Ok(pos) => {
                if !pos.iter().all(|v| v.is_finite()) {
                    err(out, "pos entries must be finite".into());
                }
            }
            Err(e) => err(out, e),
        }

        if let Ok(nx) = pp.int("nx") {
            if matches!(parsed_kind, Ok(BodyKind::CableRod)) {
                if nx < 2 {
                    err(out, "Cable Rod requires nx >= 2 segments".into());
                }
            } else if nx < 1 {
                err(out, "nx must be >= 1".into());
            }
        }
        if let Ok(ny) = pp.int("ny")
            && ny < 1
        {
            err(out, "ny must be >= 1".into());
        }
        if let Ok(nz) = pp.int("nz")
            && nz < 1
        {
            err(out, "nz must be >= 1".into());
        }

        if let Ok(rho) = pp.num("rho")
            && (!rho.is_finite() || rho <= 0.0)
        {
            err(out, "rho must be > 0 kg/m³".into());
        }
        if let Ok(young) = pp.num("young")
            && (!young.is_finite() || young <= 0.0)
        {
            err(out, "young must be > 0 Pa".into());
        }
        if let Ok(nu) = pp.num("nu")
            && (!nu.is_finite() || !(0.0..0.5).contains(&nu))
        {
            err(out, "Poisson's ratio nu must lie in [0, 0.5)".into());
        }
        if let Ok(bending) = pp.num("bending")
            && (!bending.is_finite() || bending < 0.0)
        {
            err(out, "bending stiffness must be >= 0 N·m".into());
        }
        if let Ok(damping) = pp.num("damping")
            && (!damping.is_finite() || damping < 0.0)
        {
            err(out, "damping factor must be >= 0".into());
        }
        if let Ok(substeps) = pp.int("substeps")
            && substeps < 1
        {
            err(out, "substeps must be >= 1".into());
        }
        if let Ok(iterations) = pp.int("iterations")
            && iterations < 1
        {
            err(out, "iterations must be >= 1".into());
        }
        if let Ok(friction) = pp.num("friction")
            && (!friction.is_finite() || friction < 0.0)
        {
            err(out, "friction must be >= 0".into());
        }
        if let Ok(floor_z) = pp.num("floor_z")
            && !floor_z.is_finite()
        {
            err(out, "floor_z must be finite".into());
        }
        if let Ok(ct) = pp.num("contact_thickness")
            && (!ct.is_finite() || ct <= 0.0)
        {
            err(out, "contact_thickness must be finite and > 0 m".into());
        }
        if let Ok(tc) = pp.num("temp_tc")
            && !tc.is_finite()
        {
            err(out, "temperature coefficient temp_tc must be finite".into());
        }

        let coupled = parse_coupled_bodies(&pp.text("coupled_bodies"));
        for bname in coupled {
            match p.components.iter().find(|o| o.name == bname) {
                None => err(out, format!("coupled rigid body '{bname}' was not found in the model")),
                Some(o) if !matches!(o.kind.as_str(), "body" | "floor" | "heightfield") => err(
                    out,
                    format!(
                        "coupled component '{bname}' has kind '{}' (expected a rigid 'body', 'floor', or 'heightfield')",
                        o.kind
                    ),
                ),
                Some(_) => {}
            }
        }
    }
}
