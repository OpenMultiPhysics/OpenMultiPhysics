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
use crate::library::{
    boolean, choice, func, int, interface, num, text, vec3, Cat, CompDef, Dim, Domain,
    InterfaceDef, ParamDef, Side, FREQ_STUDY,
};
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
        "mag_reluctance" => "Magnetics solver: linear or mechanically variable air-gap reluctance branch with fringing and virtual-work force",
        "mag_core" => "Magnetics solver: nonlinear saturable core branch (PCHIP B-H spline, Steinmetz/Bertotti core loss, scalar Jiles-Atherton hysteresis)",
        "mag_pm" => "Magnetics solver: permanent magnet Norton recoil branch with temperature-dependent B_r(T) and H_cJ(T)",
        "mag_flux_probe" => "Magnetics solver: zero-MMF-drop flux, B, and dΦ/dt branch probe",
        "mag_domain_2d" => "Magnetics solver: 2D planar A_z finite element solver (Tri3/Tri6, Newton-Raphson, MQS, sliding band)",
        "mag_domain_axi" => "Magnetics solver: 2D axisymmetric singularity-free u = r·A_φ finite element solver (Tri3/Tri6)",
        "mag_domain_3d" => "Magnetics solver: 3D magnetostatic scalar potential (φ_m/φ_r) and H(curl) A-V edge-element finite element solver",
        "mag_winding" => "Magnetics solver: stranded or solid-conductor FE coil winding coupled to electrical pins or prescribed current",
        "mag_magnet" => "Magnetics solver: permanent magnet FE sub-domain region (uniform, radial, or Halbach magnetization)",
        "mag_motion_link" => "Magnetics solver: electromagnetic force/torque (Arkkio/MST/virtual work) and sliding-band motion coupling",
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

fn pm_params() -> Vec<ParamDef> {
    vec![
        choice("grade", "Magnet grade", "Material", PM_GRADES, PM_GRADES[0])
            .help("Built-in generic permanent-magnet material preset (remanence B_r, recoil permeability μ_rec, intrinsic coercivity H_cJ), or Custom to enter your own parameters."),
        num("Br", "Remanence B_r (at T_ref)", "Material", "T", 1.28)
            .when("grade", &["Custom"])
            .help("Residual flux density along magnetization direction at reference temperature."),
        num("mu_rec", "Recoil permeability μ_rec", "Material", "-", 1.05)
            .when("grade", &["Custom"])
            .help("Relative recoil permeability μ_rec = (1/μ_0)·dB/dH along the second-quadrant demagnetization recoil line (typically 1.03–1.10 for NdFeB/SmCo, 1.05–1.2 for ferrite)."),
        num("Hcj", "Intrinsic coercivity H_cJ (at T_ref)", "Material", "A/m", 9.5e5)
            .when("grade", &["Custom"])
            .help("Demagnetization threshold against reverse field H_parallel < -H_cJ(T)."),
        num("alpha_Br", "Temperature coeff α_Br", "Thermal", "1/K", -0.0012)
            .help("Linear temperature drift B_r(T) = B_r,0·(1 + α_Br·(T − T_ref)); typical −0.0012/K for NdFeB."),
        num("alpha_Hcj", "Temperature coeff α_HcJ", "Thermal", "1/K", -0.0055)
            .help("Linear temperature drift H_cJ(T) = H_cJ,0·(1 + α_HcJ·(T − T_ref)); typical −0.0055/K for NdFeB."),
        num("T_ref", "Reference temperature", "Thermal", "°C", 25.0)
            .help("Reference temperature T_ref [°C] at which B_r and H_cJ are specified for thermal drift scaling."),
    ]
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
        vec![
            choice("mode", "Excitation mode", "Main", MMF_MODES, MMF_MODES[0])
                .help("Electrical winding: couples N turns with R(T) and L_end to electrical pins p/n (or i_src when open). Imposed MMF: ideal magnetomotive force source F(t) without electrical pins."),
            num("N", "Turns N", "Main", "-", 100.0)
                .when("mode", &["Electrical winding"])
                .help("Number of winding turns N: produces MMF F = N·i [A·turns] and induces back-EMF N·dΦ/dt [V] across p and n."),
            num("r", "Winding resistance R (at T_ref)", "Electrical", "Ω", 0.5)
                .when("mode", &["Electrical winding"])
                .help("DC winding resistance R [Ω] at T_ref; scales with temperature as R(T) = R·(1 + α_r·(T − T_ref)) and generates I²·R copper loss."),
            num("l_end", "End-turn leakage inductance L_end", "Electrical", "H", 0.0)
                .when("mode", &["Electrical winding"])
                .help("Series leakage inductance L_end [H] outside the modeled magnetic circuit (end turns and slot leakage), adding L_end·di/dt to terminal voltage."),
            num("alpha_r", "Resistance temp coeff α_r", "Thermal", "1/K", 0.00393)
                .when("mode", &["Electrical winding"])
                .help("Linear temperature coefficient of winding resistance [1/K] (≈ 0.00393/K for copper, 0.0043/K for aluminium, 0 for constant R)."),
            num("T_ref", "Reference temperature", "Thermal", "°C", 25.0)
                .when("mode", &["Electrical winding"])
                .help("Reference temperature T_ref [°C] at which the winding resistance R is defined."),
            func("i_src", "Current i(t) (when p/n open)", "Main", "t [s]", "A", FnSpec::Const { v: 1.0 })
                .when("mode", &["Electrical winding"])
                .help("Used only when p and n are not wired to an electrical circuit."),
            func("mmf", "Imposed MMF F(t)", "Main", "t [s]", "A·turns", FnSpec::Const { v: 100.0 })
                .when("mode", &["Imposed MMF"])
                .help("Prescribed magnetomotive force F(t) [A·turns] enforcing U_a − U_b + F(t) = 0 in Imposed MMF mode."),
            num("ac_mag", "AC excitation magnitude", "AC analysis", "A / A·turns", 1.0)
                .when("@study", FREQ_STUDY)
                .help("Small-signal harmonic excitation amplitude in Steady State frequency-sweep studies (current [A] in Electrical winding mode with open pins, or MMF [A·turns] in Imposed MMF mode)."),
            num("ac_phase", "AC phase", "AC analysis", "deg", 0.0)
                .when("@study", FREQ_STUDY)
                .help("Phase angle [deg] of the small-signal AC excitation in Steady State frequency-sweep studies."),
        ],
    ));

    v.push(cm(
        "mag_reluctance",
        "Air Gap / Reluctance",
        Dim::D0,
        &[Dim::D3],
        "⊓",
        "Linear or mechanically modulated air-gap reluctance R(x) = g(x)/(μ_0·A_eff) between magnetic nodes a and b, with optional Square-pole, McLyman, or Carter fringing corrections. Wire mech (3D rigid body) or shaft (1D shaft) to vary the gap g(x) = g_0 + stroke_scale·x and apply virtual-work force/torque F = −½ Φ² dR/dx back onto Chrono. Optionally wire stator_body (rigid body or structural FE part) or stator_shaft to measure relative displacement and apply the equal-and-opposite reaction force/torque −F (left open, the reaction goes to ground). Channels: flux, flux density, MMF drop, reluctance, gap, force/torque, energy.",
        vec![
            mag("a", Side::Left),
            mag("b", Side::Right),
            interface("mech", Domain::Mech, false, Side::Top),
            interface("stator_body", Domain::Mech, false, Side::Top),
            interface("shaft", Domain::Shaft, false, Side::Bottom),
            interface("stator_shaft", Domain::Shaft, false, Side::Bottom),
        ],
        vec![
            choice("model", "Model", "Main", REL_MODELS, REL_MODELS[0])
                .help("Geometry: computes reluctance R(x) = g(x)/(μ_0·A_eff) from gap and pole area with optional fringing and mechanical coupling. Direct reluctance: constant lump reluctance R_mag without virtual-work force."),
            num("gap", "Nominal air gap g_0", "Main", "m", 1e-3)
                .when("model", &["Geometry"])
                .help("Air-gap length g_0 [m] at zero mechanical displacement: g(x) = max(g_0 + stroke_scale·x, gap_min)."),
            num("area", "Pole area A", "Main", "m²", 1e-4)
                .when("model", &["Geometry"])
                .help("Nominal pole-face cross-sectional area A [m²] perpendicular to the gap flux (before any fringing correction)."),
            num("R_mag", "Reluctance R", "Main", "1/H", 1e6)
                .when("model", &["Direct reluctance"])
                .help("Fixed magnetic reluctance R = (U_a − U_b)/Φ [1/H = A·turns/Wb] in Direct reluctance mode."),
            boolean("fringing", "Fringing correction", "Geometry", false)
                .when("model", &["Geometry"])
                .help("Enable an analytic air-gap fringing or slotting correction that adjusts effective reluctance and dR/dg."),
            choice("fringing_model", "Fringing model", "Geometry", FRINGING_MODELS, FRINGING_MODELS[0])
                .when("model", &["Geometry"])
                .when("fringing", &["true"])
                .help("Square pole: A_eff = (√A + g)². McLyman: multiplies A by F = 1 + (g/√A)·ln(2G/g) using window length G. Carter: scales reluctance by Carter's slotting factor for slot pitch τ_s and opening b_s."),
            num("window_len", "Window length G (McLyman)", "Geometry", "m", 0.02)
                .when("model", &["Geometry"])
                .when("fringing", &["true"])
                .when("fringing_model", &["McLyman"])
                .help("Winding window length G [m] in McLyman's fringing factor F = 1 + (g/√A)·ln(2G/g) (active when G > g/2)."),
            num("slot_pitch", "Slot pitch τ_s (Carter)", "Geometry", "m", 0.01)
                .when("model", &["Geometry"])
                .when("fringing", &["true"])
                .when("fringing_model", &["Carter"])
                .help("Center-to-center stator or rotor slot pitch τ_s [m] used in Carter's air-gap slotting factor k_C = τ_s / (τ_s − γ·g)."),
            num("slot_opening", "Slot opening b_s (Carter)", "Geometry", "m", 0.003)
                .when("model", &["Geometry"])
                .when("fringing", &["true"])
                .when("fringing_model", &["Carter"])
                .help("Width of the slot opening b_s [m] facing the air gap in Carter's slotting factor (0 disables slotting increase)."),
            vec3("axis", "Motion axis (3D mech)", "Motion", "-", [0.0, 0.0, 1.0])
                .when("model", &["Geometry"])
                .help("Unit direction vector along which a wired 3D rigid body's displacement x is projected and along which the virtual-work force is applied."),
            num("stroke_scale", "Gap sensitivity dg/dx", "Motion", "m/m or m/rad", 1.0)
                .when("model", &["Geometry"])
                .help("Change in gap per unit displacement along axis (or per rad on a shaft): g(x) = g_0 + stroke_scale·x."),
            num("gap_min", "Minimum gap clamp", "Motion", "m", 1e-6)
                .when("model", &["Geometry"])
                .help("Lower floor [m] on effective gap g(x) to prevent zero-gap reluctance singularity and represent non-magnetic pole coatings or residual stop clearance."),
        ],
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
        vec![
            num("length", "Magnetic path length l_c", "Geometry", "m", 0.2)
                .help("Mean magnetic flux path length l_c [m] through this core branch; MMF drop is H·l_c and core volume is l_c·A_c·k_stack."),
            num("area", "Gross area A_c", "Geometry", "m²", 4e-4)
                .help("Gross cross-sectional area A_c [m²] of the core stack before multiplying by the lamination stacking factor k_stack."),
            num("k_stack", "Stacking factor k_stack", "Geometry", "-", 0.95)
                .help("Fraction of gross core area occupied by magnetic material (0 < k_stack ≤ 1): effective area is A_eff = k_stack·A_c (typically 0.93–0.98 for laminated steel, 1.0 for solid/ferrite cores)."),
            choice("material", "Core material", "Material", CORE_PRESETS, CORE_PRESETS[0])
                .help("Built-in generic ferromagnetic B(H) curve preset, or Custom to supply your own monotonic B(H) table."),
            func("bh_curve", "B-H table B(H)", "Material", "H [A/m]", "B [T]", default_bh_table())
                .when("material", &["Custom"])
                .help("First-quadrant B(H) magnetization points (H [A/m] → B [T]) interpolated with a C¹ monotone PCHIP spline and extended symmetrically for negative H."),
            choice("loss_model", "Core loss / hysteresis", "Loss", LOSS_MODELS, LOSS_MODELS[0])
                .help("Core loss or hysteresis model: None, Steinmetz/iGSE (cycle/waveform loss density), Bertotti (hysteresis + eddy + excess separation), or scalar Jiles-Atherton hysteresis ODE."),
            num("ks", "Steinmetz k_s", "Loss", "W/(m³·Hz^α·T^β)", 50.0)
                .when("loss_model", &["Steinmetz"])
                .help("Steinmetz coefficient k_s in volumetric sinusoidal loss density p = k_s·f^α·B_pk^β [W/m³]; internally converted to iGSE for arbitrary transient waveforms."),
            num("alpha", "Exponent α", "Loss", "-", 1.6)
                .when("loss_model", &["Steinmetz", "Bertotti"])
                .help("Frequency exponent α in Steinmetz (p = k_s·f^α·B_pk^β), or hysteresis flux-density exponent α in Bertotti (k_h·f·B_pk^α; typically 1.6–2.0)."),
            num("beta", "Flux exponent β", "Loss", "-", 2.0)
                .when("loss_model", &["Steinmetz"])
                .help("Peak flux-density exponent β in the Steinmetz/iGSE law p = k_s·f^α·B_pk^β (typically 1.8–2.6 for electrical steels and ferrites)."),
            num("kh", "Bertotti hysteresis k_h", "Loss", "W·s/(m³·T^α)", 100.0)
                .when("loss_model", &["Bertotti"])
                .help("Hysteresis loss coefficient k_h in Bertotti's 3-term separation p = k_h·f·B_pk^α + k_c·(f·B_pk)² + k_e·(f·B_pk)^1.5 [W/m³]."),
            num("kc", "Bertotti eddy k_c", "Loss", "W·s²/(m³·T²)", 0.2)
                .when("loss_model", &["Bertotti"])
                .help("Classical eddy-current loss coefficient k_c in Bertotti's law (proportional to σ·d² for lamination thickness d and conductivity σ)."),
            num("ke", "Bertotti excess k_e", "Loss", "W·s^1.5/(m³·T^1.5)", 1.0)
                .when("loss_model", &["Bertotti"])
                .help("Excess (anomalous) loss coefficient k_e in Bertotti's 3-term separation (scales with (f·B_pk)^1.5)."),
            num("Ms", "Saturation magnetization M_s", "Jiles-Atherton", "A/m", 1.55e6)
                .when("loss_model", &["Jiles-Atherton"])
                .help("Saturation magnetization M_s [A/m] of the Jiles-Atherton anhysteretic curve (B_sat ≈ μ_0·M_s ≈ 1.95 T at 1.55×10⁶ A/m)."),
            num("a", "Anhysteretic shape a", "Jiles-Atherton", "A/m", 220.0)
                .when("loss_model", &["Jiles-Atherton"])
                .help("Domain-wall density / Langevin shape parameter a [A/m] controlling the slope of the anhysteretic curve M_an(H_e) = M_s·L(H_e/a)."),
            num("alpha_ja", "Mean-field coupling α", "Jiles-Atherton", "-", 5e-4)
                .when("loss_model", &["Jiles-Atherton"])
                .help("Inter-domain Weiss mean-field coupling α in H_e = H + α·M; keep α·M_s/(3a) < 1 to avoid a multi-valued anhysteretic singularity."),
            num("k_ja", "Pinning parameter k", "Jiles-Atherton", "A/m", 160.0)
                .when("loss_model", &["Jiles-Atherton"])
                .help("Domain-wall pinning energy parameter k [A/m], setting the coercive field and hysteresis loop width."),
            num("c_ja", "Reversibility c", "Jiles-Atherton", "-", 0.20)
                .when("loss_model", &["Jiles-Atherton"])
                .help("Dimensionless reversible magnetization ratio c ∈ [0, 1) representing elastic domain-wall bending relative to irreversible wall displacement."),
            num("T_ref", "Reference temperature", "Thermal", "°C", 25.0)
                .help("Reference temperature T_ref [°C] used when the core heat interface is unwired or as the baseline core temperature."),
        ],
    ));

    let mut pm0_params = pm_params();
    pm0_params.push(num("length", "Magnet length l_m", "Geometry", "m", 0.01).help("Magnet thickness l_m [m] along the magnetization axis; sets open-circuit MMF F_oc = B_r·l_m/(μ_0·μ_rec) and internal reluctance l_m/(μ_0·μ_rec·A_m)."));
    pm0_params.push(num("area", "Magnet area A_m", "Geometry", "m²", 4e-4).help("Cross-sectional pole area A_m [m²] perpendicular to magnetization; sets short-circuit remanent flux Φ_r = B_r·A_m."));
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
        pm0_params,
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
        vec![num("area", "Effective cross-section A", "Main", "m²", 1e-4).help("Reference area A [m²] used to convert the measured branch flux Φ [Wb] into flux density B = Φ/A [T].")],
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
        vec![
            choice("formulation", "Formulation", "Solver", FORMULATIONS, FORMULATIONS[0])
                .help("Magnetostatic: DC/steady nonlinear B(H) with no eddy currents. Time-harmonic (MQS): complex phasor eddy-current solve at freq. Transient (MQS): time-stepping eddy-current and circuit-coupled solve."),
            num("depth", "Out-of-plane depth L_eff", "Geometry", "m", 0.05)
                .help("Active axial/extrusion length L_eff [m] perpendicular to the 2D plane; scales flux linkage, inductance, losses, stored energy, and forces/torques linearly."),
            choice("elem", "Element order", "Mesh", ELEM_2D, ELEM_2D[0])
                .help("2D triangular element order: Tri3 (linear A_z, piecewise-constant B, fastest) or Tri6 (quadratic A_z, linear B within elements, higher accuracy on curved air gaps)."),
            num("size", "Target element size", "Mesh", "m", 0.005)
                .help("Target edge length [m] for automatic 2D mesh generation; refine around thin air gaps and eddy-current skin depths."),
            choice("air_bc", "Outer boundary", "Boundary", AIR_BCS_2D, AIR_BCS_2D[0])
                .help("Boundary condition on the outer air boundary: Dirichlet A=0 (flux-parallel wall, zero normal B) or Kelvin far-field (open-boundary transformation approximating infinite space)."),
            num("freq", "Harmonic frequency", "Solver", "Hz", 50.0)
                .when("formulation", &["Time-harmonic (MQS)"])
                .help("Excitation frequency f [Hz] (ω = 2πf) for Time-harmonic (MQS) complex eddy-current analysis."),
            text("regions", "Inline regions JSON (fallback)", "Geometry", "")
                .help("Optional JSON array/object of multi-region 2D shapes and materials when no GeometryAsset is bound."),
        ],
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
        vec![
            choice("formulation", "Formulation", "Solver", FORMULATIONS, FORMULATIONS[0])
                .help("Magnetostatic: DC/steady nonlinear B(H) with no eddy currents. Time-harmonic (MQS): complex phasor eddy-current solve at freq. Transient (MQS): time-stepping eddy-current and circuit-coupled solve."),
            choice("elem", "Element order", "Mesh", ELEM_2D, ELEM_2D[0])
                .help("Meridional triangular element order: Tri3 (linear u = r·A_φ) or Tri6 (quadratic u with L'Hôpital axis evaluation of B_z at r = 0)."),
            num("size", "Target element size", "Mesh", "m", 0.005)
                .help("Target edge length [m] in the meridional (r, z) mesh; use fine elements across air gaps and conductive skin depths."),
            choice("air_bc", "Outer boundary", "Boundary", AIR_BCS_2D, AIR_BCS_2D[0])
                .help("Outer air-box boundary condition: Dirichlet A=0 (u = 0 on outer boundary, flux parallel to boundary) or Kelvin far-field open-boundary mapping."),
            num("freq", "Harmonic frequency", "Solver", "Hz", 50.0)
                .when("formulation", &["Time-harmonic (MQS)"])
                .help("Excitation frequency f [Hz] (ω = 2πf) for Time-harmonic (MQS) complex eddy-current analysis."),
            text("regions", "Inline regions JSON (fallback)", "Geometry", "")
                .help("Optional JSON array/object of meridional (r >= 0, z) shapes and materials when no GeometryAsset is bound."),
        ],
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
        vec![
            choice("solver", "3D solver", "Solver", SOLVERS_3D, SOLVERS_3D[0])
                .help("Scalar potential (φ_m/φ_r): fast magnetostatic nodal solver using analytic Biot-Savart coils (Circular loop, Coaxial solenoid, Rect loop). Edge elements (H(curl) A-V): vector-potential solver supporting Region/Mesh coils and MQS eddy currents."),
            choice("formulation", "Formulation", "Solver", FORMULATIONS, FORMULATIONS[0])
                .help("Magnetostatic: steady nonlinear solve without eddy currents. Time-harmonic (MQS) and Transient (MQS): eddy-current formulations (requires Edge elements H(curl) solver)."),
            choice("elem", "Element order", "Mesh", ELEM_3D, ELEM_3D[0])
                .help("Tetrahedral element order: Tet4 (linear nodal / lowest-order edge elements) or Tet10 (quadratic nodal elements for Scalar potential)."),
            num("size", "Target element size", "Mesh", "m", 0.01)
                .help("Target tetrahedral edge length [m] for automatic 3D meshing; smaller values improve accuracy at higher memory and solve cost."),
            choice("gauge", "Edge gauge", "Solver", GAUGES_3D, GAUGES_3D[0])
                .when("solver", &["Edge elements (H(curl) A-V)"])
                .help("Gauge fixing for the static curl-curl nullspace of A: Tree-cotree eliminates spanning-tree edges, Regularized adds small mass penalty ε·(A, A), and Tree-cotree + reg combines both."),
            choice("edge_linear", "Edge linear solver", "Solver", EDGE_LINEAR_3D, EDGE_LINEAR_3D[0])
                .when("solver", &["Edge elements (H(curl) A-V)"])
                .when("gauge", &["Regularized"])
                .help(
                    "Linear solver of the static Newton steps with the Regularized gauge. Direct (Cholesky / LU): sparse factorization (default). \
                     CG + AMS: conjugate gradients preconditioned by the auxiliary-space Maxwell solver (Hiptmair-Xu), memory linear in the edges, \
                     meant for large Regularized-gauge models where the factorization runs out of memory or time. Not yet benchmarked at the small \
                     regularization used here (1e-6); when CG does not converge, the step falls back to the direct solver and the log says so.",
                ),
            choice("air_bc", "Outer boundary", "Boundary", AIR_BCS_3D, AIR_BCS_3D[0])
                .help("Outer boundary condition: Dirichlet (grounded) fixes φ = 0 or tangential A×n = 0 (flux-parallel wall); Natural (Neumann) leaves flux normal to the boundary."),
            num("freq", "Harmonic frequency", "Solver", "Hz", 50.0)
                .when("formulation", &["Time-harmonic (MQS)"])
                .help("Excitation frequency f [Hz] (ω = 2πf) for Time-harmonic (MQS) complex eddy-current analysis."),
            text("regions", "Inline regions JSON (fallback)", "Geometry", "")
                .help("Optional JSON array/object of 3D solid regions and materials when no GeometryAsset is bound."),
        ],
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
        vec![
            text("region", "Region tag (go)", "Geometry", "coil")
                .help("Name of the forward (+polarity) coil region in the bound magnetic domain mesh or inline regions JSON."),
            text("return_region", "Return region tag (optional, -polarity)", "Geometry", "")
                .help("Optional name of the return (−polarity) conductor region carrying equal and opposite current in 2D planar windings; leave empty for single-region or axisymmetric coils."),
            choice("type", "Conductor type", "Main", WINDING_TYPES, WINDING_TYPES[0])
                .help("Stranded: uniform current density J = N·i/A_coil across fine insulated turns (no skin/proximity eddies). Solid conductor: massive single-turn bar solving full eddy-current redistribution using σ."),
            int("turns", "Turns N", "Main", 100)
                .help("Number of series turns N in a stranded coil (scales MMF, flux linkage, and back-EMF; solid conductors use 1 turn per region)."),
            num("fill", "Copper fill factor", "Main", "-", 0.5)
                .help("Slot/window conductor fill fraction (0 < fill ≤ 1) used when computing effective copper cross-section and automatic DC resistance."),
            int("polarity", "Polarity (+1 / -1)", "Main", 1)
                .help("Current orientation sign (+1 or −1) multiplying the winding current in the go region (and inverted in return_region)."),
            num("r_dc", "DC resistance (0 = auto/none)", "Electrical", "Ω", 0.0)
                .help("Active-length DC resistance R_dc [Ω] at T_ref for stranded windings (0 uses zero active resistance unless r_end is set; ignored for solid conductors whose active resistance comes from σ)."),
            num("r_end", "End-turn resistance R_end", "Electrical", "Ω", 0.0)
                .help("Additional series resistance R_end [Ω] at T_ref representing out-of-plane end turns and leads outside the FE domain."),
            num("l_end", "End-turn inductance L_end", "Electrical", "H", 0.0)
                .help("Additional series leakage inductance L_end [H] for out-of-plane end turns not captured by a 2D FE cross-section."),
            num("sigma", "Conductivity σ (at T_ref)", "Thermal", "S/m", 5.8e7)
                .help("Electrical conductivity σ [S/m] at T_ref (≈ 5.8×10⁷ S/m for annealed copper, 3.5×10⁷ S/m for aluminium); governs eddy currents in Solid conductor mode."),
            num("alpha_r", "Resistance temp coeff α_r", "Thermal", "1/K", 0.00393)
                .help("Linear temperature coefficient of resistance [1/K] (≈ 0.00393/K for copper): scales R(T) = R_ref·(1 + α_r·(T − T_ref)) and σ(T) inversely."),
            num("T_ref", "Reference temperature", "Thermal", "°C", 25.0)
                .help("Reference temperature T_ref [°C] at which R_dc, R_end, and σ are specified."),
            func("i_src", "Current i(t) (when p/n open)", "Main", "t [s]", "A", FnSpec::Const { v: 1.0 })
                .help("Prescribed current when p and n are not wired to an electrical circuit."),
            num("ac_mag", "AC current magnitude", "AC analysis", "A", 1.0)
                .when("@study", FREQ_STUDY)
                .help("Peak/phasor current amplitude [A] driving this winding in Time-harmonic (MQS) or Steady State AC studies when electrical pins are open."),
            num("ac_phase", "AC phase", "AC analysis", "deg", 0.0)
                .when("@study", FREQ_STUDY)
                .help("Phase angle [deg] of the harmonic current phasor in Time-harmonic (MQS) or Steady State AC studies."),
            choice("coil_shape", "3D Biot-Savart shape", "3D Coil", COIL_SHAPES_3D, COIL_SHAPES_3D[0])
                .help("Region / Mesh: the winding's region(s) carry a solenoidal current (cut-plane potential), which only the 3D edge solver (H(curl)) drives. Circular loop, Coaxial solenoid, Rect loop: analytic Biot-Savart sources, which only the 3D scalar potential solver (φ_r / two-potential) drives. A winding whose shape does not match the 3D solver carries no current and is reported as a model error."),
            vec3("center", "Coil center", "3D Coil", "m", [0.0, 0.0, 0.0])
                .help("Analytic shapes: center of the loop or solenoid. Region / Mesh: a point on the cut plane through which the coil current is imposed (the plane contains the axis)."),
            vec3("axis", "Coil axis / normal", "3D Coil", "-", [0.0, 0.0, 1.0])
                .help("Analytic shapes: coil axis (loop normal). Region / Mesh: axis the current circulates around; the cut plane contains it."),
            num("radius", "Inner / loop radius", "3D Coil", "m", 0.05)
                .when("coil_shape", &["Circular loop", "Coaxial solenoid", "Rect loop"])
                .help("Circular loop: loop radius [m]. Coaxial solenoid: inner radius [m]. Rect loop: half-width [m] along the first in-plane axis (full width = 2·radius)."),
            num("r_outer", "Outer radius / span v", "3D Coil", "m", 0.06)
                .when("coil_shape", &["Coaxial solenoid", "Rect loop"])
                .help("Coaxial solenoid: outer winding radius [m] (≥ inner radius). Rect loop: half-height [m] along the second in-plane axis (full span = 2·r_outer)."),
            num("coil_len", "Axial length / cross thickness", "3D Coil", "m", 0.02)
                .when("coil_shape", &["Coaxial solenoid", "Rect loop"])
                .help("Coaxial solenoid: axial length [m] along the coil axis. Rect loop: square wire-bundle cross-section side length [m]."),
        ],
    ));

    let mut fem_pm_params = pm_params();
    fem_pm_params.insert(0, text("region", "Region tag", "Geometry", "magnet").help("Name of the permanent-magnet sub-domain region in the bound FE domain mesh or inline regions JSON."));
    fem_pm_params.push(choice("dir_mode", "Magnetization pattern", "Orientation", DIR_MODES, DIR_MODES[0]).help("Spatial orientation of the remanent magnetization vector: Uniform along dir, Radial outward/alternating from origin, or continuous Halbach array around origin."));
    fem_pm_params.push(vec3("dir", "Magnetization direction", "Orientation", "-", [0.0, 1.0, 0.0]).when("dir_mode", &["Uniform"]).help("Direction vector of uniform remanent magnetization B_r (normalized automatically to unit length)."));
    fem_pm_params.push(int("pole_pairs", "Pole pairs (Halbach / radial)", "Orientation", 4).when("dir_mode", &["Radial", "Halbach"]).help("Number of magnetic pole pairs p around a full 360° circle for Radial or Halbach magnetization patterns."));
    fem_pm_params.push(vec3("origin", "Pattern center", "Orientation", "m", [0.0, 0.0, 0.0]).when("dir_mode", &["Radial", "Halbach"]).help("Center point [m] from which the azimuthal angle θ is measured for Radial and Halbach magnetization patterns."));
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
        fem_pm_params,
    ));

    v.push(cm(
        "mag_motion_link",
        "Magnetic–Mechanical Motion Link",
        Dim::D2,
        &[Dim::D3],
        "⇄",
        "Couples moving region(s) of a magnetic FE domain to a Chrono 3D rigid body, 1D shaft, or structural FE part. Reads pose/angle at each step (updating sliding-band mortar interfaces when enabled), computes electromagnetic force/torque via Arkkio, Maxwell Stress Tensor, or Coulomb-Eggs virtual work, and applies resultant wrenches or distributed nodal Maxwell/Lorentz forces onto Chrono. The wrench (world frame, torque about the origin attribute) acts on the moving side wired to body / shaft: the force at the world point origin plus the pure torque. The opposite wrench (same point, same frame) acts on the stator wired to stator_body (rigid body, ground, or structural FE part) / stator_shaft; left open, the stator is ground and takes the reaction (a shaft always reacts on the ground shaft). Wire the stator interfaces only when no second link already computes the field wrench on the stator, otherwise the stator is loaded twice (the link then skips its own reaction and says so in the run log). Channels: force x/y/z/|F|, torque x/y/z (on the moving side, world frame), displacement, velocity.",
        vec![
            mag("domain", Side::Left),
            interface("body", Domain::Mech, false, Side::Right),
            interface("shaft", Domain::Shaft, false, Side::Top),
            interface("fe_part", Domain::Mech, false, Side::Bottom),
            interface("stator_body", Domain::Mech, false, Side::Right),
            interface("stator_shaft", Domain::Shaft, false, Side::Top),
        ],
        vec![
            text("region", "Moving region(s) (comma-sep)", "Geometry", "rotor")
                .help("Comma-separated names of the FE domain regions that move with the coupled body/shaft and on which electromagnetic force/torque is integrated."),
            text("air_regions", "Air/gap regions (optional)", "Geometry", "air,gap")
                .help("Comma-separated names of surrounding air-gap regions whose elements adjacent to the moving body are used for Arkkio, MST, or virtual-work force evaluation."),
            choice("motion", "Motion type", "Motion", MOTION_TYPES, MOTION_TYPES[0])
                .help("Rotation: couples angular position and electromagnetic torque about axis through origin. Translation: couples linear displacement and force along axis."),
            vec3("axis", "Motion / rotation axis", "Motion", "-", [0.0, 0.0, 1.0])
                .help("Unit vector defining the rotation axis (Rotation) or linear translation direction (Translation); for 2D planar domains, use (0, 0, 1) for rotation."),
            vec3("origin", "Torque / gap origin", "Motion", "m", [0.0, 0.0, 0.0])
                .help("Fixed world point [m] about which the electromagnetic torque r × F is computed and at which the force acts (it does not follow the body), and the center of the circular sliding band. The lever arm to the center of mass of the body is evaluated with the current pose, so any offset and any body orientation are handled. The reaction on the stator uses the same point."),
            boolean("sliding_band", "Sliding-band mortar interface (2D)", "Motion", false)
                .help("Enable a non-conforming circular sliding-band mortar interface in a 2D planar domain so the rotor mesh rotates smoothly without remeshing."),
            num("gap_radius", "Air-gap sliding radius", "Motion", "m", 0.03)
                .when("sliding_band", &["true"])
                .help("Radius [m] of the circular sliding-band interface centered at origin inside the air gap."),
            text("rotor_region", "Rotor side regions (comma-sep)", "Motion", "rotor")
                .when("sliding_band", &["true"])
                .help("Comma-separated FE regions belonging to the rotating side of the 2D sliding-band interface."),
            text("stator_region", "Stator air-gap region (optional)", "Motion", "air")
                .when("sliding_band", &["true"])
                .help("Optional stator-side air-gap region name bordering the outer side of the 2D sliding band."),
            num("sym_mult", "Sector symmetry multiplier", "Motion", "-", 1.0)
                .help("Periodic sector count (≥ 1) multiplying computed torque/force to full-machine values and setting the sliding-band periodic sector angle 2π/sym_mult."),
            choice("force_method", "Force / torque method", "Force", FORCE_METHODS, FORCE_METHODS[0])
                .help("Arkkio / MST: integrates the Maxwell stress tensor (or Arkkio's radial air-gap formula for rotating machines) over air-gap elements. Virtual work: Coulomb-Eggs virtual-work shell integral over adjacent air elements."),
            boolean("map_fe_loads", "Map nodal Maxwell/Lorentz forces to FE part", "Force", false)
                .help("Project distributed electromagnetic surface/volume forces onto the mesh nodes of a wired structural FE part (fe_part) for coupled magneto-structural deformation or NVH."),
        ],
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
        vec![
            vec3("pos", "Sample coordinates (x, y, z)", "Main", "m", [0.0, 0.0, 0.0])
                .help("Spatial location [m] inside the FE domain where the magnetic field is sampled (in 2D planar use (x, y, 0); in 2D axisymmetric use (r, z, 0) with r ≥ 0)."),
            choice("component", "Signal component", "Main", PROBE_COMPONENTS, PROBE_COMPONENTS[0])
                .help("Field quantity routed to the signal output pin 'out': |B|, Bx, By, Bz [T], |H| [A/m], Az (2D A_z [Wb/m] or axi r·A_φ [Wb], unavailable in 3D), or Jz [A/m²]."),
            num("radius", "Averaging radius (0 = point)", "Main", "m", 0.0)
                .help("Radius [m] of a circular (2D) or spherical (3D) region over which element field values are averaged; 0 samples directly at pos."),
        ],
    ));

    v
}

/// Usage notes of the magnetics components (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_magnetic(kind) {
        return "";
    }
    "Magnetics components span 0D reluctance networks (mag_ground, mag_mmf, mag_reluctance, mag_core, mag_pm, mag_flux_probe) and 2D/axisymmetric/3D finite-element domains (mag_domain_2d, mag_domain_axi, mag_domain_3d with mag_winding, mag_magnet, mag_motion_link, mag_field_probe). Every connected 0D reluctance island must include at least one mag_ground (U = 0 A·turns); 0D reluctance nodes and FE domain pins must not be mixed on the same magnetic node. Quasi-static MQS formulations neglect displacement current ∂D/∂t (valid for dimensions well below the electromagnetic wavelength). 2D planar domains neglect out-of-plane end-winding fields unless r_end and l_end are provided on mag_winding; 2D axisymmetric domains require r ≥ 0 in the (r, z) meridional plane. Electrical pins p/n wire directly to el_* circuits, heat interfaces couple losses and temperatures to th_* networks, and mag_motion_link / mag_reluctance couple electromagnetic forces and torques to Chrono shafts, rigid bodies, and structural FE parts."
}
