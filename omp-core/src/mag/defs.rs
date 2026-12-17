//! Library definitions of the magnetics components (`mag_*`):
//!
//! * Tier 0 (0D reluctance networks): `mag_ground`, `mag_mmf`, `mag_reluctance`, `mag_core`,
//!   `mag_pm`, `mag_flux_probe`
//! * Tier 1/2 (2D planar, 2D axisymmetric, and 3D FEA): `mag_domain_2d`, `mag_domain_axi`,
//!   `mag_domain_3d`, `mag_winding`, `mag_magnet`, `mag_motion_link`, `mag_field_probe`.
//!
//! All attributes use SI units: $B$ [T], $H$ [A/m], $\Phi$ [Wb], $\mathcal{F}$ [A·turns],
//! $\mathcal{R}$ [1/H], $\sigma$ [S/m], length/position [m], area [m²], temperature in °C.

use super::is_magnetic;
use super::params::{
    MagCoreParams, MagDomain2dParams, MagDomain3dParams, MagDomainAxiParams, MagFieldProbeParams, MagFluxProbeParams,
    MagMagnetParams, MagMmfParams, MagMotionLinkParams, MagPmParams, MagReluctanceParams, MagWindingParams,
};
use crate::comp_def::{Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side, interface};
use crate::model::FnSpec;

pub const MMF_MODES: &[&str] = &["Electrical winding", "Imposed MMF"];
pub const REL_MODELS: &[&str] = &["Geometry", "Direct reluctance"];
pub const FRINGING_MODELS: &[&str] = &["Square pole", "McLyman", "Carter"];
pub const CORE_PRESETS: &[&str] = &[
    "Non-oriented electrical steel (M19-class)",
    "Non-oriented electrical steel (0.35 mm)",
    "MnZn power ferrite",
    "1018 Steel",
    "Fe-49Co-2V alloy",
    "Cast iron",
    "Custom",
];
pub const LOSS_MODELS: &[&str] = &["None", "Steinmetz", "Bertotti", "Jiles-Atherton"];
pub const PM_GRADES: &[&str] = &["N42 NdFeB", "SmCo", "Ferrite Y30", "Alnico 5", "Custom"];
pub const FORMULATIONS: &[&str] = &["Magnetostatic", "Time-harmonic (MQS)", "Transient (MQS)"];
pub const ELEM_2D: &[&str] = &["Tri3", "Tri6"];
pub const ELEM_3D: &[&str] = &["Tet4", "Tet10"];
pub const AIR_BCS_2D: &[&str] = &["Dirichlet A=0", "Kelvin far-field"];
pub const AIR_BCS_3D: &[&str] = &["Dirichlet (grounded)", "Natural (Neumann)"];
pub const SOLVERS_3D: &[&str] = &["Scalar potential (φ_m/φ_r)", "Edge elements (H(curl) A-V)"];
pub const GAUGES_3D: &[&str] = &["Tree-cotree", "Regularized", "Tree-cotree + reg"];
/// Linear solvers of the 3D edge-element static solve (Regularized gauge).
pub const EDGE_LINEAR_3D: &[&str] = &["Direct (Cholesky / LU)", "CG + AMS"];
pub const WINDING_TYPES: &[&str] = &["Stranded", "Solid conductor"];
pub const COIL_SHAPES_3D: &[&str] = &["Region / Mesh", "Circular loop", "Coaxial solenoid", "Rect loop"];
pub const DIR_MODES: &[&str] = &["Uniform", "Radial", "Halbach"];
pub const MOTION_TYPES: &[&str] = &["Rotation", "Translation"];
pub const FORCE_METHODS: &[&str] = &["Arkkio / MST", "Virtual work"];
pub const PROBE_COMPONENTS: &[&str] = &["|B|", "Bx", "By", "Bz", "|H|", "Az", "Jz"];

/// Generic silicon-steel-like $B(H)$ table for `Custom` cores.
pub fn default_bh_table() -> FnSpec {
    FnSpec::Table {
        pts: vec![
            [0.0, 0.0],
            [100.0, 0.45],
            [250.0, 0.95],
            [600.0, 1.32],
            [1500.0, 1.52],
            [5000.0, 1.72],
            [20000.0, 1.94],
            [100000.0, 2.15],
        ],
    }
}

fn mag(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Magnetic, false, side)
}

fn mag_owner(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Magnetic, true, side)
}

fn elec(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Electric, false, side)
}

fn heat(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Heat, false, side)
}

fn sig(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Signal, false, side)
}

fn mag_object(kind: &str) -> &'static str {
    match kind {
        "mag_ground" => "Magnetics solver: magnetic scalar potential reference node (U = 0 A·turns)",
        "mag_mmf" => "Magnetics solver: MMF source / electrical winding gyrator in modified magnetic nodal analysis",
        "mag_reluctance" => {
            "Magnetics solver: linear or mechanically variable air-gap reluctance branch with fringing and virtual-work force"
        }
        "mag_core" => {
            "Magnetics solver: nonlinear saturable core branch (PCHIP B-H spline, Steinmetz/Bertotti core loss, scalar Jiles-Atherton hysteresis)"
        }
        "mag_pm" => {
            "Magnetics solver: permanent magnet Norton recoil branch with temperature-dependent B_r(T) and H_cJ(T)"
        }
        "mag_flux_probe" => "Magnetics solver: zero-MMF-drop flux, B, and dΦ/dt branch probe",
        "mag_domain_2d" => {
            "Magnetics solver: 2D planar A_z finite element solver (Tri3/Tri6, Newton-Raphson, MQS, sliding band)"
        }
        "mag_domain_axi" => {
            "Magnetics solver: 2D axisymmetric singularity-free u = r·A_φ finite element solver (Tri3/Tri6)"
        }
        "mag_domain_3d" => {
            "Magnetics solver: 3D magnetostatic scalar potential (φ_m/φ_r) and H(curl) A-V edge-element finite element solver"
        }
        "mag_winding" => {
            "Magnetics solver: stranded or solid-conductor FE coil winding coupled to electrical pins or prescribed current"
        }
        "mag_magnet" => {
            "Magnetics solver: permanent magnet FE sub-domain region (uniform, radial, or Halbach magnetization)"
        }
        "mag_motion_link" => {
            "Magnetics solver: electromagnetic force/torque (Arkkio/MST/virtual work) and sliding-band motion coupling"
        }
        "mag_field_probe" => "Magnetics solver: spatial FE magnetic field probe (B, H, A, J)",
        _ => "Magnetics solver: magnetic network or finite element component",
    }
}

fn cm(
    kind: &'static str,
    name: &'static str,
    dim: Dim,
    also: &'static [Dim],
    icon: &'static str,
    description: &'static str,
    interfaces: Vec<InterfaceDef>,
    params: Vec<ParamDef>,
) -> CompDef {
    CompDef {
        kind,
        name,
        dim,
        cat: Cat::Magnetic,
        also,
        icon,
        chrono: mag_object(kind),
        description,
        interfaces,
        params,
    }
}

pub fn defs() -> Vec<CompDef> {
    let mut v = Vec::new();

    // =========================================================================
    // Tier 0: 0D Magnetic Reluctance Network
    // =========================================================================
    v.push(cm(
        "mag_ground",
        "Magnetic Reference",
        Dim::D0,
        &[Dim::D3],
        "⏚",
        "Reference node (magnetic scalar potential U = 0 A·turns) for a 0D reluctance network. Every connected magnetic reluctance island requires at least one Magnetic Reference.",
        vec![mag_owner("m", Side::Top)],
        vec![],
    ));

    v.push(cm(
        "mag_mmf",
        "Winding / MMF Source",
        Dim::D0,
        &[Dim::D3],
        "∿",
        "Magnetomotive force source or electrical winding in a 0D reluctance network: U_a − U_b + N·i = 0, v = R(T)·i + L_end·di/dt + N·dΦ/dt. Wire p/n to an Electrical circuit (coupled implicitly via exact Thevenin companion matrix) or leave p/n open to drive with i_src / imposed MMF. Wire heat to a Thermal Mass to export I²R copper loss and take R(T). Channels: flux, MMF, current, voltage, back-EMF, copper loss.",
        vec![
            mag("a", Side::Left),
            mag("b", Side::Right),
            elec("p", Side::Top),
            elec("n", Side::Bottom),
            heat("heat", Side::Bottom),
        ],
        MagMmfParams::param_defs(),
    ));

    v.push(cm(
        "mag_reluctance",
        "Air Gap / Reluctance",
        Dim::D0,
        &[Dim::D3],
        "⊓",
        "Linear or mechanically modulated air-gap reluctance R(x) = g(x)/(μ_0·A_eff) between magnetic nodes a and b, with optional Square-pole, McLyman, or Carter fringing corrections. Wire mech (3D rigid body or structural FE part) or shaft (1D shaft) to vary the gap g(x) = g_0 + stroke_scale·x and apply virtual-work force/torque F = −½ Φ² dR/dx back onto Chrono (for FE parts, distributed onto the coupled FE nodes and updated live from nodal deformation). Optionally wire stator_body (rigid body or structural FE part) or stator_shaft to measure relative displacement and apply the equal-and-opposite reaction force/torque −F (left open, the reaction goes to ground). Channels: flux, flux density, MMF drop, reluctance, gap, force/torque, energy.",
        vec![
            mag("a", Side::Left),
            mag("b", Side::Right),
            interface("mech", Domain::Mech, false, Side::Top),
            interface("stator_body", Domain::Mech, false, Side::Top),
            interface("shaft", Domain::Shaft, false, Side::Bottom),
            interface("stator_shaft", Domain::Shaft, false, Side::Bottom),
        ],
        MagReluctanceParams::param_defs(),
    ));

    v.push(cm(
        "mag_core",
        "Saturable Magnetic Core",
        Dim::D0,
        &[Dim::D3],
        "◫",
        "Nonlinear saturable ferromagnetic core branch with path length l_c, gross area A_c, and lamination stacking factor k_stack. Supports C¹ monotonic PCHIP B-H curves (built-in steel/ferrite presets or custom table), Steinmetz/iGSE/Bertotti core loss separation, and optional scalar Jiles-Atherton hysteresis ODE. Wire heat to export core loss to a thermal network. Channels: flux, flux density, field, rel permeability, core loss, temperature.",
        vec![
            mag("a", Side::Left),
            mag("b", Side::Right),
            heat("heat", Side::Bottom),
        ],
        MagCoreParams::param_defs(),
    ));

    v.push(cm(
        "mag_pm",
        "Permanent Magnet (0D)",
        Dim::D0,
        &[Dim::D3],
        "NS",
        "Permanent magnet Norton/Thevenin recoil branch oriented from node a to node b (positive open-circuit MMF drives flux out of b). Tracks temperature-dependent remanence B_r(T) and intrinsic coercivity H_cJ(T) via optional heat interface, and flags irreversible demagnetization when H < −H_cJ(T). Channels: flux, flux density, field, demagnetized.",
        vec![
            mag("a", Side::Left),
            mag("b", Side::Right),
            heat("heat", Side::Bottom),
        ],
        MagPmParams::param_defs(),
    ));

    v.push(cm(
        "mag_flux_probe",
        "Flux / Field Probe (0D)",
        Dim::D0,
        &[Dim::D3],
        "Φ",
        "Ideal zero-MMF-drop series branch probe (U_a = U_b) that measures magnetic flux Φ [Wb], flux density B = Φ/A [T], and induced EMF per turn dΦ/dt [V]. Optional signal output feeds Control blocks (ctl_pid). Channels: flux, flux density, dΦ/dt.",
        vec![
            mag("a", Side::Left),
            mag("b", Side::Right),
            sig("out", Side::Top),
        ],
        MagFluxProbeParams::param_defs(),
    ));

    // =========================================================================
    // Tier 1 & Tier 2: 2D/Axi & 3D Magnetic FEA
    // =========================================================================
    v.push(cm(
        "mag_domain_2d",
        "2D Planar Magnetic Domain",
        Dim::D2,
        &[Dim::D3],
        "B2",
        "2D planar magnetic vector potential A_z finite element domain (Tri3 or Tri6, nonlinear Newton-Raphson, Time-Harmonic MQS, Transient MQS, and circular/linear sliding-band mortar rotation). Bind a multi-region 2D GeometryAsset or supply inline regions JSON; wire mag_winding, mag_magnet, mag_motion_link, and mag_field_probe to its domain interface. Assumes 2D planar symmetry (out-of-plane depth L_eff, end effects neglected unless r_end/l_end given on windings). Channels: stored energy, co-energy, max |B|, total eddy loss, total core loss.",
        vec![
            mag_owner("domain", Side::Bottom),
            heat("heat", Side::Top),
        ],
        MagDomain2dParams::param_defs(),
    ));

    v.push(cm(
        "mag_domain_axi",
        "2D Axisymmetric Magnetic Domain",
        Dim::D2,
        &[Dim::D3],
        "Bφ",
        "2D axisymmetric singularity-free modified flux u = r·A_φ finite element domain in meridional (r, z) coordinates (r ≥ 0). Supports Tri3 and Tri6 (L'Hôpital axis B_z on Tri6), nonlinear B(H), Time-Harmonic MQS eddy currents, Transient MQS, and virtual-work/MST axial forces. Channels: stored energy, co-energy, max |B|, total eddy loss, total core loss.",
        vec![
            mag_owner("domain", Side::Bottom),
            heat("heat", Side::Top),
        ],
        MagDomainAxiParams::param_defs(),
    ));

    v.push(cm(
        "mag_domain_3d",
        "3D Magnetic Domain",
        Dim::D3,
        &[],
        "B3",
        "3D magnetic finite element domain supporting Tier 2a scalar potential (φ_m / reduced φ_r / coupled two-potential with analytic Biot-Savart coil sources on Tet4/Tet10) and Tier 2b H(curl) A-V edge elements (Tet4 with tree-cotree gauge, solenoidal coil currents, static, time-harmonic MQS, and transient MQS). Channels: stored energy, co-energy, max |B|, total eddy loss, total core loss.",
        vec![
            mag_owner("domain", Side::Bottom),
            heat("heat", Side::Top),
        ],
        MagDomain3dParams::param_defs(),
    ));

    v.push(cm(
        "mag_winding",
        "FE Winding / Coil",
        Dim::D2,
        &[Dim::D3],
        "◎",
        "Multi-turn stranded coil or solid massive conductor assigned to named region(s) of a 2D, axisymmetric, or 3D magnetic domain (or a 3D Biot-Savart coil primitive). Wire p/n to an Electrical circuit for full terminal voltage-current-flux coupling, or leave open to impose current i_src(t). Wire heat to exchange copper + eddy losses and temperature. Channels: current, voltage, flux linkage, inductance, back-EMF, copper loss, eddy loss.",
        vec![
            mag("domain", Side::Left),
            elec("p", Side::Top),
            elec("n", Side::Bottom),
            heat("heat", Side::Right),
        ],
        MagWindingParams::param_defs(),
    ));

    v.push(cm(
        "mag_magnet",
        "FE Permanent Magnet Region",
        Dim::D2,
        &[Dim::D3],
        "M",
        "Permanent magnet specification for a named region in a 2D, axisymmetric, or 3D magnetic domain. Supports uniform, radial, and Halbach magnetization patterns, temperature-dependent B_r(T) and H_cJ(T) via optional heat interface, and demagnetization margin tracking. Channels: mean B, min H_parallel, eddy loss, demag margin.",
        vec![
            mag("domain", Side::Left),
            heat("heat", Side::Bottom),
        ],
        MagMagnetParams::param_defs(),
    ));

    v.push(cm(
        "mag_motion_link",
        "Magnetic–Mechanical Motion Link",
        Dim::D2,
        &[Dim::D3],
        "⇄",
        "Couples moving or deforming region(s) of a magnetic FE domain to a Chrono 3D rigid body, 1D shaft, or structural FE part. Reads pose/angle at each step (updating sliding-band mortar interfaces when enabled), and when wired to fe_part extracts live structural nodal displacements and rotations to smoothly morph the coupled magnetic region(s) and surrounding air-gap mesh via harmonic Laplace smoothing with Jacobian anti-inversion clamping (small-to-moderate air-gap deformation assumption without remeshing, capturing gap-dependent reluctance, negative magnetic stiffness, and motional back-EMF dλ/dt). Computes electromagnetic force/torque via Arkkio, Maxwell Stress Tensor, or Coulomb-Eggs virtual work, and applies resultant wrenches (or distributed nodal Maxwell/Lorentz forces when map_fe_loads is enabled) onto Chrono. The wrench (world frame, torque about the origin attribute) acts on the moving side wired to body / shaft / fe_part: the force at the world point origin plus the pure torque. The opposite wrench (same point, same frame) acts on the stator wired to stator_body (rigid body, ground, or structural FE part) / stator_shaft; left open, the stator is ground and takes the reaction (a shaft always reacts on the ground shaft). Wire the stator interfaces only when no second link already computes the field wrench on the stator, otherwise the stator is loaded twice (the link then skips its own reaction and says so in the run log). Channels: force x/y/z/|F|, torque x/y/z (on the moving side, world frame), displacement, velocity.",
        vec![
            mag("domain", Side::Left),
            interface("body", Domain::Mech, false, Side::Right),
            interface("shaft", Domain::Shaft, false, Side::Top),
            interface("fe_part", Domain::Mech, false, Side::Bottom),
            interface("stator_body", Domain::Mech, false, Side::Right),
            interface("stator_shaft", Domain::Shaft, false, Side::Top),
        ],
        MagMotionLinkParams::param_defs(),
    ));

    v.push(cm(
        "mag_field_probe",
        "Spatial Field Probe (FE)",
        Dim::D2,
        &[Dim::D3],
        "⌖",
        "Samples magnetic field quantities (B_x, B_y, B_z, |B|, |H|, A_z, J_z) at a point or spherical/circular average inside a 2D, axisymmetric, or 3D magnetic domain. Optional signal output feeds Control blocks (ctl_pid). Az is the out-of-plane vector potential A_z [Wb/m] in a 2D planar domain and the flux function r·A_φ [Wb] (= flux / 2π) in an axisymmetric one; it is not defined in 3D domains (model-check error). Channels: Bx, By, Bz, |B|, |H|, Jz, Az, signal.",
        vec![
            mag("domain", Side::Left),
            sig("out", Side::Top),
        ],
        MagFieldProbeParams::param_defs(),
    ));

    v
}

/// Per-attribute help overrides for the magnetics domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `mag_*` components.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if is_magnetic(kind) { Some(notes(kind)) } else { None }
}

/// Usage notes of the magnetics components (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_magnetic(kind) {
        return "";
    }
    "Magnetics components span 0D reluctance networks (mag_ground, mag_mmf, mag_reluctance, mag_core, mag_pm, mag_flux_probe) and 2D/axisymmetric/3D finite-element domains (mag_domain_2d, mag_domain_axi, mag_domain_3d with mag_winding, mag_magnet, mag_motion_link, mag_field_probe). Every connected 0D reluctance island must include at least one mag_ground (U = 0 A·turns); 0D reluctance nodes and FE domain pins must not be mixed on the same magnetic node. Quasi-static MQS formulations neglect displacement current ∂D/∂t (valid for dimensions well below the electromagnetic wavelength). 2D planar domains neglect out-of-plane end-winding fields unless r_end and l_end are provided on mag_winding; 2D axisymmetric domains require r ≥ 0 in the (r, z) meridional plane. Electrical pins p/n wire directly to el_* circuits, heat interfaces couple losses and temperatures to th_* networks, and mag_motion_link / mag_reluctance couple electromagnetic forces and torques to Chrono shafts, rigid bodies, and structural FE parts."
}
