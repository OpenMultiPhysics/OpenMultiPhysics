//! Typed parameter schemas and case-parameter-aware accessors ([`crate::define_params!`])
//! for finite element parts (`fe_line`, `fe_shell`, `fe_solid`).
//!
//! `numerics` layer: depends only on `crate::comp_def` (`schema`), `crate::typed_params`
//! (`schema`), and `crate::params` (`schema`).

use crate::comp_def::CONTACT_TYPES;

/// Complete 3D FE solid physics selections (extends `comp_types::PHYSICS_3D` with Creep and Signorini).
pub const FE_SOLID_PHYSICS: &[&str] = &[
    "Elastic (corotational / ANCF)",
    "Thermal (multiphysics)",
    "Thermo-elastic (multiphysics)",
    "Hyperelastic Neo-Hookean (multiphysics)",
    "Hyperelastic Mooney-Rivlin (multiphysics)",
    "Hyperelastic Ogden (multiphysics)",
    "Signorini (multiphysics)",
    "Elastoplastic J2 (multiphysics)",
    "Creep (multiphysics)",
    "Scalar field: heat conduction (Tetra 4_P)",
    "Scalar field: electrostatics (Tetra 4_P)",
];

/// Active FE contact surface options (every option other than `"None"`).
pub const CONTACT_ACTIVE: &[&str] = &["Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"];

/// Beam elements supporting rectangular/circular cross sections and Poisson's ratio.
pub const BEAMS: &[&str] = &[
    "Euler beam",
    "IGA beam (Cosserat rod)",
    "Tapered Timoshenko beam",
    "Tapered Timoshenko beam (FPM)",
    "ANCF beam 3243",
    "ANCF beam 3333",
];

/// Beams with a mass-proportional Rayleigh damping α (the IGA Cosserat section damping is
/// stiffness-proportional only).
pub const ROT_BEAMS: &[&str] = &["Euler beam", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)"];

/// 1D elements carrying elastic modulus `E` and density `rho`.
pub const LINE_ELASTIC: &[&str] = &[
    "Euler beam",
    "IGA beam (Cosserat rod)",
    "Tapered Timoshenko beam",
    "Tapered Timoshenko beam (FPM)",
    "ANCF beam 3243",
    "ANCF beam 3333",
    "ANCF cable",
    "Truss bar",
];

/// 1D elements using Rayleigh stiffness-proportional damping `beta`.
pub const LINE_BETA: &[&str] = &[
    "Euler beam",
    "IGA beam (Cosserat rod)",
    "Tapered Timoshenko beam",
    "Tapered Timoshenko beam (FPM)",
    "ANCF cable",
    "Truss bar",
];

/// Shell elements using Rayleigh stiffness-proportional damping `beta`.
pub const SHELL_REISSNER_LIKE: &[&str] = &["Reissner shell (4-node)", "BST thin shell (triangle)"];

/// ANCF shell elements using structural damping `damping`.
pub const SHELL_ANCF: &[&str] = &["ANCF shell 3423 (4-node)", "ANCF shell 3443 (4-node)", "ANCF shell 3833 (8-node)"];

/// Shell elements with transverse shear moduli `Gxz` / `Gyz`.
pub const SHELL_SHEAR: &[&str] =
    &["Reissner shell (4-node)", "ANCF shell 3423 (4-node)", "ANCF shell 3443 (4-node)", "ANCF shell 3833 (8-node)"];

/// 3D elastic corotational / ANCF physics selection.
pub const PH_ELASTIC: &[&str] = &["Elastic (corotational / ANCF)"];

/// 3D physics selections using isotropic Young's modulus `E` and Poisson ratio `nu`.
pub const PH_HAS_E: &[&str] = &[
    "Elastic (corotational / ANCF)",
    "Thermo-elastic (multiphysics)",
    "Hyperelastic Neo-Hookean (multiphysics)",
    "Elastoplastic J2 (multiphysics)",
    "Creep (multiphysics)",
];

/// 3D physics selections carrying mass density `rho`.
pub const PH_HAS_RHO: &[&str] = &[
    "Elastic (corotational / ANCF)",
    "Thermal (multiphysics)",
    "Thermo-elastic (multiphysics)",
    "Hyperelastic Neo-Hookean (multiphysics)",
    "Hyperelastic Mooney-Rivlin (multiphysics)",
    "Hyperelastic Ogden (multiphysics)",
    "Signorini (multiphysics)",
    "Elastoplastic J2 (multiphysics)",
    "Creep (multiphysics)",
    "Scalar field: heat conduction (Tetra 4_P)",
];

/// 3D physics selections supporting self-weight gravity.
pub const PH_HAS_GRAVITY: &[&str] = &[
    "Elastic (corotational / ANCF)",
    "Thermo-elastic (multiphysics)",
    "Hyperelastic Neo-Hookean (multiphysics)",
    "Hyperelastic Mooney-Rivlin (multiphysics)",
    "Hyperelastic Ogden (multiphysics)",
    "Signorini (multiphysics)",
    "Elastoplastic J2 (multiphysics)",
    "Creep (multiphysics)",
];

/// 3D thermal and thermo-elastic physics selections.
pub const PH_THERMAL: &[&str] =
    &["Thermal (multiphysics)", "Thermo-elastic (multiphysics)", "Scalar field: heat conduction (Tetra 4_P)"];

/// Help text for rolling friction coefficient (length unit, m).
pub const ROLLING_HELP: &str = "Rolling friction coefficient μ_r, a length (typical 1e-4 … 1e-3 m): the contact resists rolling with a torque of up to μ_r × normal force (a sphere rolling on a plane decelerates at 5·μ_r·g/(7·R)). 0 = off. A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value.";

/// Help text for spinning friction coefficient (length unit, m).
pub const SPINNING_HELP: &str = "Spinning friction coefficient μ_s, a length (typical 1e-4 … 1e-3 m): the contact resists relative rotation about the contact normal with a torque of up to μ_s × normal force. 0 = off. A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value.";

crate::define_params! {
    /// Contact surface settings shared by `fe_line`, `fe_shell`, and `fe_solid`
    /// (`ChContactSurfaceMesh` / `NodeCloud` / `SegmentSet`, SMC material).
    pub struct FeContactParams {
        contact: choice("Contact surface", "Contact", CONTACT_TYPES, "None")
            .help("Lets the part collide with contact-enabled bodies, floors and other FE parts (smooth contact, SMC).\n• Surface mesh: boundary faces of solids and shells; mesh–mesh contact\n• Node cloud: a small sphere at every node; cheap, node–surface contact only\n• Segments: swept spheres along beam and cable elements"),
        contact_radius: num("Sphere-swept thickness", "Contact", "m", 0.002)
            .help("Radius swept around faces / segments, or node sphere radius. Small positive values make contact robust (Chrono demos use 1–3 mm).")
            .when("contact", CONTACT_ACTIVE),
        contact_friction: num("Friction coefficient", "Contact", "-", 0.3)
            .help("Coulomb friction coefficient μ [-] of the FE contact surface (a contact pair uses the smaller coefficient of its two surfaces).")
            .when("contact", CONTACT_ACTIVE),
        contact_restitution: num("Restitution", "Contact", "-", 0.2)
            .help("Coefficient of restitution of the contact surface (a contact pair uses the smaller of its two surfaces; SMC: the Hertz / Hooke damping is set to give it).")
            .when("contact", CONTACT_ACTIVE),
        contact_rolling_friction: num("Rolling friction coefficient", "Contact", "m", 0.0)
            .help(ROLLING_HELP)
            .when("contact", CONTACT_ACTIVE),
        contact_spinning_friction: num("Spinning friction coefficient", "Contact", "m", 0.0)
            .help(SPINNING_HELP)
            .when("contact", CONTACT_ACTIVE),
        contact_young: num("Contact Young's modulus", "Contact", "Pa", 1e7)
            .help("Penalty stiffness of the SMC (Hertz) contact model; lower values allow larger penetration but permit larger time steps.")
            .when("contact", CONTACT_ACTIVE),
    }
}

/// Line elements supporting Chrono::Modal component mode synthesis (6-DOF nodes).
pub const LINE_MODAL: &[&str] = &[
    "Euler beam",
    "IGA beam (Cosserat rod)",
    "Tapered Timoshenko beam",
    "Tapered Timoshenko beam (FPM)",
];

/// Shell elements supporting Chrono::Modal component mode synthesis (6-DOF nodes).
pub const SHELL_MODAL: &[&str] = &["Reissner shell (4-node)"];

/// Solid elements supporting Chrono::Modal component mode synthesis (3-DOF corotational nodes).
pub const SOLID_MODAL: &[&str] = &[
    "Tetra 4 (corotational)",
    "Tetra 10 (corotational)",
    "Hexa 8 (corotational)",
    "Hexa 20 (corotational)",
];

crate::define_params! {
    /// Modal reduction settings (`Chrono::Modal`) shared by `fe_line`, `fe_shell`, and `fe_solid`.
    pub struct FeReductionParams {
        reduce: boolean("Modal reduction (Chrono::Modal)", "Model reduction", false)
            .help("Reduces the part with modal coordinates: connection-area nodes stay as boundary nodes, and all other nodes are replaced by modal coordinates. Supports Euler, IGA, and Timoshenko beams, Reissner 4-node shells (6-DOF nodes), and corotational Tet4, Tet10, Hex8, and Hex20 solids (3-DOF nodes); ANCF, truss, BST, and field parts are refused. Both methods (Craig-Bampton and Herting) need the interfaces of the geometry as boundary nodes."),
        n_modes: int("Retained modes", "Model reduction", 8)
            .when("reduce", &["true"]),
        reduction: choice("Method", "Model reduction", &["Craig-Bampton", "Herting"], "Craig-Bampton")
            .when("reduce", &["true"])
            .help("Craig-Bampton: static constraint modes plus fixed-interface modes. Herting: static constraint modes plus free-interface (free-free) modes of the whole part, for parts that are free or lightly supported (needs at least 6 retained modes: the rigid-body modes)."),
        static_correction: boolean("Static correction (mode acceleration)", "Model reduction", true)
            .when("reduce", &["true"])
            .help("Enables Chrono::Modal mode-acceleration static correction for residual flexibility of truncated higher modes (default true)."),
        modal_zeta: num("Uniform modal damping ζ", "Model reduction", "-", 0.0)
            .when("reduce", &["true"])
            .help("Optional uniform modal damping ratio ζ [-] applied to retained modes via ChCmsDampingFactorRayleigh (0 = use part Rayleigh α, β damping only)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `fe_line` (1D beams, cables, trusses, springs).
    pub struct FeLineParams {
        order: int("B-spline order", "Elements", 3)
            .when("element", &["IGA beam (Cosserat rod)"]),
        section: choice("Section", "Section", &["Rectangular", "Circular"], "Rectangular")
            .when("element", BEAMS),
        wy: num("Width Y (or diameter)", "Section", "m", 0.02)
            .when("element", BEAMS),
        wz: num("Width Z", "Section", "m", 0.02)
            .when("element", BEAMS)
            .when("section", &["Rectangular"]),
        ydir: vec3("Section Y direction", "Section", "-", [0.0, 1.0, 0.0])
            .when("element", BEAMS),
        d: num("Diameter", "Section", "m", 0.01)
            .when("element", &["ANCF cable", "Truss bar"]),
        k: num("Spring stiffness", "Spring", "N/m", 1e4)
            .when("element", &["Spring-damper"]),
        c: num("Spring damping", "Spring", "N·s/m", 10.0)
            .when("element", &["Spring-damper"]),
        e_mod("E"): num("Young's modulus", "Material", "Pa", 2.1e11)
            .when("element", LINE_ELASTIC),
        nu: num("Poisson ratio", "Material", "-", 0.3)
            .when("element", BEAMS),
        rho: num("Density", "Material", "kg/m³", 7800.0)
            .when("element", LINE_ELASTIC),
        alpha: num("Rayleigh α (mass)", "Material", "1/s", 0.0)
            .when("element", ROT_BEAMS),
        beta: num("Rayleigh β (stiffness)", "Material", "s", 1e-4)
            .when("element", LINE_BETA),
        rayleigh: boolean("Rotary inertia (Rayleigh beam)", "Section", false)
            .when("element", &["Euler beam"])
            .help("Euler-Bernoulli beam with the rotational inertia of the section (better high-frequency modes of thick beams)."),
        plastic: boolean("Elastoplastic section", "Plasticity", false)
            .when("element", &["IGA beam (Cosserat rod)"])
            .help("The section yields when the axial or shear force, or the bending or torsion moment, reaches its yield value (lumped plasticity with linear hardening)."),
        yield_n: num("Yield force (axial, shear)", "Plasticity", "N", 1e5)
            .when("plastic", &["true"])
            .when("element", &["IGA beam (Cosserat rod)"]),
        yield_m: num("Yield moment (bending, torsion)", "Plasticity", "N·m", 1e3)
            .when("plastic", &["true"])
            .when("element", &["IGA beam (Cosserat rod)"]),
        hardening: num("Hardening ratio", "Plasticity", "-", 0.0)
            .when("plastic", &["true"])
            .when("element", &["IGA beam (Cosserat rod)"])
            .help("post-yield stiffness as a fraction of the elastic stiffness"),
        stress_c: num("Outer fibre distance c", "Stress recovery", "m", 0.0)
            .when("element", &["IGA beam (Cosserat rod)"])
            .help("Section data of the Beam Stress Monitor: σ = |N/A ± M_z·c/I| from the cut force N and the moment M_z about the section z axis. Enter 0 to use the section's own value (c = Width Y / 2, the diameter / 2 of a circular section)."),
        stress_area: num("Area A for the axial stress", "Stress recovery", "m²", 0.0)
            .when("element", &["IGA beam (Cosserat rod)"])
            .help("0: area of the section (rectangular or circular)."),
        stress_inertia: num("Second moment of area I", "Stress recovery", "m⁴", 0.0)
            .when("element", &["IGA beam (Cosserat rod)"])
            .help("0: second moment of area of the section about its z axis (Width Z · Width Y³ / 12, or π·d⁴/64)."),
        damping: num("Damping coefficient (stiffness-proportional)", "Material", "s", 0.05)
            .when("element", &["ANCF beam 3243", "ANCF beam 3333"]),
        gravity: boolean("Self weight (automatic gravity)", "Material", true),
        vel: vec3("Initial velocity", "Initial state", "m/s", [0.0; 3])
            .help("Velocity of every node at t = 0 (a flexible part moving with the rigid bodies it is attached to)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `fe_shell` (2D Reissner / ANCF / BST shells).
    pub struct FeShellParams {
        t: num("Thickness", "Section", "m", 0.005),
        layup: text("Laminate layup (plies)", "Section", "")
            .help("Plies from the bottom up, one per line: '<material> <thickness> [mm|um] <angle in deg>' (materials carbon_epoxy, e_glass_epoxy, nafems_r0031, custom:E1:E2:G12:nu12:rho; thickness in m; optional 'yield=<Pa> h=<Pa>'), or a stacking notation '[0/90]s carbon_epoxy 0.5 mm'. Angle 0 = along the element x axis. Empty: single layer from the Section / Material attributes. The laminate thickness replaces Thickness."),
        fiber: num("Fiber angle", "Section", "deg", 0.0)
            .when("material", &["Orthotropic"]),
        material: choice("Material model", "Material", &["Isotropic", "Orthotropic"], "Isotropic"),
        e_mod("E"): num("Young's modulus", "Material", "Pa", 7e10)
            .when("material", &["Isotropic"]),
        nu: num("Poisson ratio", "Material", "-", 0.33)
            .when("material", &["Isotropic"]),
        ex("Ex"): num("Young's modulus E_x", "Material", "Pa", 7e10)
            .when("material", &["Orthotropic"]),
        ey("Ey"): num("Young's modulus E_y", "Material", "Pa", 7e10)
            .when("material", &["Orthotropic"]),
        nuxy: num("Poisson ratio ν_xy", "Material", "-", 0.3)
            .when("material", &["Orthotropic"]),
        gxy("Gxy"): num("Shear modulus G_xy", "Material", "Pa", 2.6e10)
            .when("material", &["Orthotropic"]),
        gxz("Gxz"): num("Shear modulus G_xz", "Material", "Pa", 2.6e10)
            .when("material", &["Orthotropic"])
            .when("element", SHELL_SHEAR),
        gyz("Gyz"): num("Shear modulus G_yz", "Material", "Pa", 2.6e10)
            .when("material", &["Orthotropic"])
            .when("element", SHELL_SHEAR),
        rho: num("Density", "Material", "kg/m³", 2700.0),
        beta: num("Rayleigh β (stiffness)", "Material", "s", 0.0)
            .when("element", SHELL_REISSNER_LIKE),
        damping: num("Structural damping (stiffness-proportional)", "Material", "s", 0.01)
            .when("element", SHELL_ANCF),
        gravity: boolean("Self weight (automatic gravity)", "Material", true),
    }
}

crate::define_params! {
    /// Leading physics-mode selector for `fe_solid` (precedes the dynamic `element` selector).
    pub struct FeSolidModeParams {
        physics: choice("Physics", "Elements", FE_SOLID_PHYSICS, "Elastic (corotational / ANCF)"),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `fe_solid` (3D elastic, thermal,
    /// thermo-elastic, hyperelastic, elastoplastic, and electrostatic solids).
    pub struct FeSolidParams {
        e_mod("E"): num("Young's modulus", "Material", "Pa", 2.1e11)
            .when("physics", PH_HAS_E),
        nu: num("Poisson ratio", "Material", "-", 0.3)
            .when("physics", PH_HAS_E),
        rho: num("Density", "Material", "kg/m³", 7800.0)
            .when("physics", PH_HAS_RHO),
        beta: num("Rayleigh β (stiffness)", "Material", "s", 1e-4)
            .when("physics", PH_ELASTIC),
        ray_alpha: num("Rayleigh α (mass)", "Material", "1/s", 0.0)
            .when("physics", PH_ELASTIC)
            .help("mass-proportional Rayleigh damping"),
        plasticity: choice("Plasticity", "Plasticity", &["None", "J2 (von Mises)", "Drucker-Prager", "Drucker-Prager cap"], "None")
            .when("element", &["Hexa ANCF 3813_9"])
            .help("Finite-strain elastoplasticity of the Hexa ANCF 3813_9 element (Hencky strain, return mapping). Use J2 for metals and Drucker-Prager (with cap) for soils and granular media."),
        yield_stress("yield"): num("Yield stress", "Plasticity", "Pa", 2e5)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["J2 (von Mises)", "Drucker-Prager", "Drucker-Prager cap"]),
        hardening_slope: num("Hardening slope", "Plasticity", "Pa", 0.0)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["J2 (von Mises)", "Drucker-Prager", "Drucker-Prager cap"]),
        friction_angle: num("Friction angle", "Plasticity", "deg", 10.0)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager", "Drucker-Prager cap"]),
        dilatancy: num("Dilatancy angle", "Plasticity", "deg", 0.0)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager", "Drucker-Prager cap"]),
        dp_match: choice("Meaning of the yield stress", "Plasticity", &["Shear", "Compression", "Tension"], "Shear")
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager", "Drucker-Prager cap"])
            .help("Which test the Yield stress belongs to (linear Drucker-Prager cone √J2 + η·p = ξ·c with η = tan φ/√3, p = tr σ/3 positive in tension). Shear: ξ = 1/√3, the intercept q = √(3 J2) of the cone on the q axis (pure-shear strength c/√3, uniaxial compressive strength c/(1 − tan φ/3)). Compression: ξ = (1 − tan φ/3)/√3, so the uniaxial compressive strength is the Yield stress. Tension: ξ = (1 + tan φ/3)/√3, so the uniaxial tensile strength is the Yield stress."),
        cap_beta: num("Cap ratio β", "Plasticity", "-", 0.0)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager cap"])
            .help("Shape of the elliptical cap: its extent along the pressure axis relative to its height, (p − p_t + a)²/β² + J2/η² = a² with the cone apex pressure p_t = ξ·c/η and the hardening distance a. 0 selects 0.5·tan(friction angle) (cap eccentricity 0.5)."),
        cap_hardening: text("Cap hardening table", "Plasticity", "0:1e6, 0.02:2e6, 0.05:6e6")
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager cap"])
            .help("Hydrostatic compression strength of the cap p_b [Pa] versus the plastic volumetric compaction α (> 0 when the soil compacts), as 'α:p_b' pairs separated by commas or lines, α increasing, at least two pairs; the first pair gives the initial cap position. The table is extrapolated linearly outside its range. The compaction hardens the cap: a(α) = (p_b + p_t)/(1 + β) is the distance between the cone apex and the cone-cap junction."),
        sy: num("Yield stress σ_y", "Plasticity", "Pa", 2.5e8)
            .when("physics", &["Elastoplastic J2 (multiphysics)"])
            .help("Initial uniaxial von Mises yield stress σ_y [Pa] (> 0; typical 200–500 MPa for structural steels)."),
        h_iso: num("Isotropic hardening modulus", "Plasticity", "Pa", 0.0)
            .when("physics", &["Elastoplastic J2 (multiphysics)"])
            .help("slope of the uniaxial yield stress vs. equivalent plastic strain"),
        sigma_inf: num("Saturation yield stress (Voce)", "Plasticity", "Pa", 2.5e8)
            .when("physics", &["Elastoplastic J2 (multiphysics)"])
            .help("≤ σ_y: no Voce term"),
        voce_delta: num("Saturation rate (Voce)", "Plasticity", "-", 0.0)
            .when("physics", &["Elastoplastic J2 (multiphysics)"])
            .help("Exponential Voce hardening saturation rate δ [-] in σ_y(ε_p) = σ_y0 + H_iso·ε_p + (σ_∞ − σ_y0)·(1 − exp(−δ·ε_p)); 0 disables the Voce term."),
        h_kin: num("Kinematic hardening modulus", "Plasticity", "Pa", 0.0)
            .when("physics", &["Elastoplastic J2 (multiphysics)"])
            .help("Prager linear kinematic hardening (Bauschinger effect); uniaxial plastic modulus = isotropic + kinematic"),
        strain_measure: choice("Strain measure", "Plasticity", &["Small strain (Green-Lagrange, additive)", "Finite strain (logarithmic, multiplicative)"], "Small strain (Green-Lagrange, additive)")
            .when("physics", &["Elastoplastic J2 (multiphysics)"])
            .help("Small strain: additive split of the Green-Lagrange strain with the hardening law applied to the 2nd Piola-Kirchhoff stress; valid for large rotations with small strains (a few %). Finite strain: multiplicative split F = F_e·F_p with logarithmic (Hencky) elastic strain and the exponential return mapping (Simo 1992); the hardening law gives the true (Kirchhoff) flow stress, so a tension bar reaches its load maximum and can neck. Use it above a few % plastic strain. Kinematic hardening must be 0 with the finite strain measure."),
        c10: num("C10", "Material", "Pa", 4e5)
            .when("physics", &["Hyperelastic Mooney-Rivlin (multiphysics)", "Signorini (multiphysics)"])
            .help("First deviatoric polynomial coefficient C10 [Pa] in W_dev = C10·(Ī_1 − 3) + C01·(Ī_2 − 3) + C20·(Ī_1 − 3)² (any real sign supported; small-strain shear modulus G0 = 2·(C10 + C01))."),
        c01: num("C01", "Material", "Pa", 1e5)
            .when("physics", &["Hyperelastic Mooney-Rivlin (multiphysics)", "Signorini (multiphysics)"])
            .help("Second deviatoric polynomial coefficient C01 [Pa] in W_dev = C10·(Ī_1 − 3) + C01·(Ī_2 − 3) + C20·(Ī_1 − 3)² (any real sign supported; C01 = C20 = 0 reduces to Neo-Hookean)."),
        c20: num("C20", "Material", "Pa", 0.0)
            .when("physics", &["Signorini (multiphysics)"])
            .help("Quadratic first-invariant Signorini coefficient C20 [Pa] in W_dev = C10·(Ī_1 − 3) + C01·(Ī_2 − 3) + C20·(Ī_1 − 3)² (any real sign supported)."),
        kappa: num("Bulk modulus", "Material", "Pa", 5e7)
            .when("physics", &["Hyperelastic Mooney-Rivlin (multiphysics)", "Hyperelastic Ogden (multiphysics)", "Signorini (multiphysics)"])
            .help("Volumetric bulk modulus κ [Pa] (> 0) controlling compressibility of the hyperelastic solid (nearly incompressible elastomers use κ ≫ μ, typical 10⁷–10⁹ Pa)."),
        creep_law: choice("Creep law", "Creep", &["Norton", "Time-hardening", "Strain-hardening"], "Norton")
            .when("physics", &["Creep (multiphysics)"])
            .help("Power-law viscoplastic creep law: Norton (ε̇_c = A·q^N), Bailey-Norton Time-hardening (ε̇_c = A·q^N·t^M, M > −1), or Strain-hardening (ε̇_c = [A·(M+1)^M·q^N·ε_c^M]^{1/(M+1)}, M > −1)."),
        creep_a: num("Creep coefficient A", "Creep", "Pa^-N/s", 1e-25)
            .when("physics", &["Creep (multiphysics)"])
            .help("Creep pre-factor A ≥ 0 in ε̇_c = A·q^N (or A·q^N·t^M) with equivalent stress q in Pa and time t in s."),
        creep_n: num("Stress exponent N", "Creep", "-", 3.0)
            .when("physics", &["Creep (multiphysics)"])
            .help("Power-law stress exponent N > 0."),
        creep_m: num("Time / strain exponent M", "Creep", "-", 0.0)
            .when("physics", &["Creep (multiphysics)"])
            .when("creep_law", &["Time-hardening", "Strain-hardening"])
            .help("Bailey-Norton primary creep exponent M > −1 (e.g. −0.5 for decelerating primary creep; 0 reduces to secondary Norton creep)."),
        ogden_mu1: num("Ogden μ1", "Material", "Pa", 6.3e5)
            .when("physics", &["Hyperelastic Ogden (multiphysics)"])
            .help("First Ogden shear coefficient μ1 [Pa] in W_dev = Σ (μ_i/α_i)·(λ̄_1^{α_i} + λ̄_2^{α_i} + λ̄_3^{α_i} − 3); each active pair requires μ_i·α_i > 0."),
        ogden_a1: num("Ogden α1", "Material", "-", 1.3)
            .when("physics", &["Hyperelastic Ogden (multiphysics)"])
            .help("First Ogden stretch exponent α1 [-] paired with μ1 (must have the same sign as μ1 so μ1·α1 > 0)."),
        ogden_mu2: num("Ogden μ2", "Material", "Pa", 1.2e3)
            .when("physics", &["Hyperelastic Ogden (multiphysics)"])
            .help("Second Ogden shear coefficient μ2 [Pa] (0 omits term 2; when nonzero, requires μ2·α2 > 0)."),
        ogden_a2: num("Ogden α2", "Material", "-", 5.0)
            .when("physics", &["Hyperelastic Ogden (multiphysics)"])
            .help("Second Ogden stretch exponent α2 [-] paired with μ2 (must have the same sign as μ2 when μ2 ≠ 0)."),
        ogden_mu3: num("Ogden μ3", "Material", "Pa", -1.0e4)
            .when("physics", &["Hyperelastic Ogden (multiphysics)"])
            .help("Third Ogden shear coefficient μ3 [Pa] (0 omits term 3; when nonzero, requires μ3·α3 > 0)."),
        ogden_a3: num("Ogden α3", "Material", "-", -2.0)
            .when("physics", &["Hyperelastic Ogden (multiphysics)"])
            .help("terms with μ = 0 are ignored; every term needs μ·α > 0"),
        k: num("Thermal conductivity", "Material", "W/(m·K)", 45.0)
            .when("physics", PH_THERMAL),
        cp: num("Specific heat", "Material", "J/(kg·K)", 460.0)
            .when("physics", PH_THERMAL)
            .help("Specific heat capacity at constant pressure c_p [J/(kg·K)] governing transient thermal inertia ρ·c_p·∂T/∂t (typical ≈ 460 for steel, ≈ 900 for aluminium)."),
        alpha: num("Thermal expansion", "Material", "1/K", 1.2e-5)
            .when("physics", &["Thermo-elastic (multiphysics)"]),
        eps: num("Permittivity", "Material", "F/m", 8.854e-12)
            .when("physics", &["Scalar field: electrostatics (Tetra 4_P)"]),
        sigma: num("Conductivity", "Material", "S/m", 0.0)
            .when("physics", &["Scalar field: electrostatics (Tetra 4_P)"])
            .help("electrical conductivity of a leaky dielectric: free charge relaxes with τ = ε/σ (0: perfect insulator); regions with another ε or σ: Dielectric Region"),
        sigma_tc: num("Conductivity temp. coeff. α_T", "Material", "1/K", 0.0)
            .when("physics", &["Scalar field: electrostatics (Tetra 4_P)"])
            .help("Linear temperature coefficient of resistivity α_T [1/K] in σ(T) = σ_0 / (1 + α_T·(T − T_ref)); 0 keeps conductivity constant (typical metals ≈ +0.0039 1/K for Cu, +0.0043 1/K for Al)."),
        t_ref: num("Reference temperature T_ref", "Material", "K", 293.15)
            .when("physics", &["Scalar field: electrostatics (Tetra 4_P)"])
            .help("Reference temperature T_ref [K] at which the nominal electrical conductivity σ_0 is specified."),
        electro_force: boolean("Electrostatic force / deformation coupling", "Material", false)
            .when("physics", &["Scalar field: electrostatics (Tetra 4_P)"])
            .help("Compute Maxwell electrostatic surface traction ½εE² on electrodes, transfer forces onto bodies or structural FE parts wired to electrode 'mech' interfaces, and deform the dielectric mesh via harmonic ALE smoothing with live capacitance updates."),
        t0("T0"): num("Initial temperature", "Initial state", "K", 293.0)
            .when("physics", PH_THERMAL),
        vel: vec3("Initial velocity", "Initial state", "m/s", [0.0; 3])
            .when("physics", PH_HAS_GRAVITY)
            .help("Initial translational velocity [vx, vy, vz] [m/s] of every node at t = 0 (for dynamic impact such as Taylor bar or moving flexible solids)."),
        gravity: boolean("Self weight (automatic gravity)", "Material", true)
            .when("physics", PH_HAS_GRAVITY),
    }
}
