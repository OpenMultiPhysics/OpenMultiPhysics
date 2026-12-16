//! Typed parameter schemas (`define_params!`) for all seven `solid_*` model-map components.

use super::PLANES;

// --- solid_elastic_2d ---
pub(super) const ELASTIC_SHAPES: &[&str] = &["Plate with hole", "Ring sector"];
pub(super) const ELASTIC_PLATE: &[&str] = &["Plate with hole"];
pub(super) const ELASTIC_RING: &[&str] = &["Ring sector"];
pub(super) const ELASTIC_ELEMS: &[&str] = &["Q8 (quadratic)", "Q4 (bilinear)"];

// --- solid_contact_2d ---
pub(super) const CONTACT_CONFIGS: &[&str] = &["Cylinder on block (Hertz)", "Block on block (sliding)"];
pub(super) const CONTACT_HERTZ: &[&str] = &["Cylinder on block (Hertz)"];
pub(super) const CONTACT_SLIDE: &[&str] = &["Block on block (sliding)"];
pub(super) const CONTACT_MODES: &[&str] = &["Frictionless", "Coulomb friction", "Tied (bonded)"];
pub(super) const CONTACT_COULOMB: &[&str] = &["Coulomb friction"];
pub(super) const CONTACT_BASES: &[&str] = &["Standard", "Dual"];
pub(super) const CONTACT_TCC: &[&str] = &[
    "None (bodies insulated from each other)",
    "Constant conductance",
    "Cooper-Mikic-Yovanovich (pressure dependent)",
];
pub(super) const CONTACT_TCC_CONST: &[&str] = &["Constant conductance"];
pub(super) const CONTACT_TCC_CMY: &[&str] = &["Cooper-Mikic-Yovanovich (pressure dependent)"];
pub(super) const CONTACT_PARTITION: &[&str] = &["Effusivity ratio (Blok)", "Given fraction"];
pub(super) const CONTACT_PART_GIVEN: &[&str] = &["Given fraction"];

// --- solid_crack_2d ---
pub(super) const CRACK_CONFIGS: &[&str] = &["Centre crack (tension)", "Edge crack (tension)"];

// --- solid_cohesive_2d ---
pub(super) const COHESIVE_SPECIMENS: &[&str] = &["DCB (mode I)", "ENF (mode II)"];
pub(super) const COHESIVE_PATHS: &[&str] =
    &["Displacement control (+ viscous η)", "Arc length (dissipation)", "Arc length + viscous η"];
pub(super) const COHESIVE_DISP: &[&str] = &["Displacement control (+ viscous η)"];
pub(super) const COHESIVE_ARC: &[&str] = &["Arc length (dissipation)", "Arc length + viscous η"];
pub(super) const COHESIVE_VISC: &[&str] = &["Displacement control (+ viscous η)", "Arc length + viscous η"];

// --- solid_rve ---
pub(super) const RVE_INCLUSIONS: &[&str] =
    &["Fibres (square array)", "Spheres (cubic array)", "Layers", "Short fibres (Mori-Tanaka, analytic)"];
pub(super) const RVE_VOXEL: &[&str] = &["Fibres (square array)", "Spheres (cubic array)", "Layers"];
pub(super) const RVE_SHORT: &[&str] = &["Short fibres (Mori-Tanaka, analytic)"];
pub(super) const RVE_CLOSURES: &[&str] = &["Hybrid", "Linear", "Quadratic"];

// --- solid_drape ---
pub(super) const DRAPE_SURFACES: &[&str] = &["Hemisphere", "Half cylinder"];
pub(super) const DRAPE_CYL: &[&str] = &["Half cylinder"];

// --- solid_cure ---
pub(super) const CURE_MODES: &[&str] = &["Isothermal", "Ramp and hold", "Adiabatic"];
pub(super) const CURE_RAMP: &[&str] = &["Ramp and hold"];
pub(super) const CURE_ADIA: &[&str] = &["Adiabatic"];

const TRUE: &[&str] = &["true"];

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `solid_elastic_2d`.
    pub struct SolidElastic2dParams {
        shape: choice("Specimen", "Geometry", ELASTIC_SHAPES, "Plate with hole")
            .help("Plate with hole: Static study (tension). Ring sector: Modal study (cyclic-symmetry modes)."),
        half_w: num("Half-width w", "Geometry", "m", 0.1)
            .when("shape", ELASTIC_PLATE)
            .help("The plate is 2w × 2w; the quarter x, y ≥ 0 is modelled."),
        hole_r: num("Hole radius r", "Geometry", "m", 0.01)
            .when("shape", ELASTIC_PLATE),
        sigma: num("Remote tension σ", "Geometry", "Pa", 100.0e6)
            .when("shape", ELASTIC_PLATE)
            .help("Uniform traction on the edges x = ±w."),
        r_in: num("Inner radius", "Geometry", "m", 0.09)
            .when("shape", ELASTIC_RING),
        r_out: num("Outer radius", "Geometry", "m", 0.1)
            .when("shape", ELASTIC_RING),
        n_sectors: int("Number of sectors N", "Cyclic symmetry", 12)
            .when("shape", ELASTIC_RING),
        harmonic: int("Harmonic index k (−1: all)", "Cyclic symmetry", -1)
            .when("shape", ELASTIC_RING)
            .help("Nodal diameters to solve: one k in 0 … N/2, or −1 for all of them. The number of modes per k is the study's number of modes."),
        e: num("Young's modulus E", "Material", "Pa", 200.0e9),
        nu: num("Poisson's ratio ν", "Material", "-", 0.3),
        alpha: num("Thermal expansion α", "Material", "1/K", 12.0e-6),
        t_ref: num("Reference temperature T_ref", "Material", "K", 293.15),
        rho: num("Density ρ", "Material", "kg/m³", 7850.0)
            .when("shape", ELASTIC_RING),
        plane: choice("Plane state", "Material", PLANES, "Plane stress"),
        thickness: num("Thickness", "Material", "m", 0.01),
        element: choice("Element", "Mesh", ELASTIC_ELEMS, "Q8 (quadratic)"),
        n_t: int("Elements along the hole / sector arc", "Mesh", 16),
        n_r: int("Elements radially", "Mesh", 10),
        submodel: boolean("Submodel the hole region", "Submodel", true)
            .when("shape", ELASTIC_PLATE),
        cut_ratio: num("Cut radius / hole radius", "Submodel", "-", 3.0)
            .when("submodel", TRUE)
            .when("shape", ELASTIC_PLATE),
        sub_refine: int("Submodel refinement factor", "Submodel", 3)
            .when("submodel", TRUE)
            .when("shape", ELASTIC_PLATE)
            .help("Submodel elements = factor × the global ones along the arc and radially."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `solid_contact_2d`.
    pub struct SolidContact2dParams {
        config: choice("Configuration", "Configuration", CONTACT_CONFIGS, "Cylinder on block (Hertz)"),
        radius: num("Cylinder radius R", "Configuration", "m", 0.01)
            .when("config", CONTACT_HERTZ),
        approach: num("Approach δ of the cylinder", "Configuration", "m", 1.0e-4)
            .when("config", CONTACT_HERTZ)
            .help("Prescribed downward displacement of the cylinder centre line."),
        width: num("Block width L", "Configuration", "m", 1.0)
            .when("config", CONTACT_SLIDE),
        h_top: num("Upper block height H1", "Configuration", "m", 0.5)
            .when("config", CONTACT_SLIDE),
        h_base: num("Base height H2", "Configuration", "m", 0.5)
            .when("config", CONTACT_SLIDE),
        pressure: num("Pressure p on the upper block", "Configuration", "Pa", 2.0e6)
            .when("config", CONTACT_SLIDE),
        drag: num("Tangential drag δ_t of the top face", "Configuration", "m", 5.0e-3)
            .when("config", CONTACT_SLIDE)
            .help("Large enough for full slip: δ_t ≫ μ p H1 / G."),
        e1: num("E of body 1 (cylinder / upper block)", "Materials", "Pa", 210.0e9),
        nu1: num("ν of body 1", "Materials", "-", 0.3),
        e2: num("E of body 2 (block / base)", "Materials", "Pa", 210.0e9),
        nu2: num("ν of body 2", "Materials", "-", 0.3),
        plane: choice("Plane state", "Materials", PLANES, "Plane strain"),
        thickness: num("Thickness", "Materials", "m", 1.0),
        mode: choice("Interface", "Contact", CONTACT_MODES, "Frictionless"),
        mu: num("Friction coefficient μ", "Contact", "-", 0.3)
            .when("mode", CONTACT_COULOMB),
        basis: choice("Lagrange multiplier basis", "Contact", CONTACT_BASES, "Standard")
            .help("Standard: robust default. Dual (biorthogonal): localized constraints, same accuracy on the patch test."),
        thermal: boolean("Frictional heating and conduction", "Frictional heating and conduction", false)
            .when("config", CONTACT_SLIDE),
        speed: num("Sliding speed v", "Frictional heating and conduction", "m/s", 0.005)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        k1: num("Conductivity of body 1", "Frictional heating and conduction", "W/(m·K)", 50.0)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        rho1: num("Density of body 1", "Frictional heating and conduction", "kg/m³", 7850.0)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        cp1: num("Specific heat of body 1", "Frictional heating and conduction", "J/(kg·K)", 460.0)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        k2: num("Conductivity of body 2", "Frictional heating and conduction", "W/(m·K)", 60.0)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        rho2: num("Density of body 2", "Frictional heating and conduction", "kg/m³", 8800.0)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        cp2: num("Specific heat of body 2", "Frictional heating and conduction", "J/(kg·K)", 380.0)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        partition: choice("Heat partition", "Frictional heating and conduction", CONTACT_PARTITION, "Effusivity ratio (Blok)")
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        f_upper: num("Fraction into body 1", "Frictional heating and conduction", "-", 0.5)
            .when("partition", CONTACT_PART_GIVEN)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        tcc: choice("Contact conductance", "Frictional heating and conduction", CONTACT_TCC, "Constant conductance")
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        h_c: num("Conductance h", "Frictional heating and conduction", "W/(m²·K)", 5.0e4)
            .when("tcc", CONTACT_TCC_CONST)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        slope: num("Mean asperity slope m", "Frictional heating and conduction", "-", 0.1)
            .when("tcc", CONTACT_TCC_CMY)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        roughness: num("RMS roughness σ", "Frictional heating and conduction", "m", 1.0e-6)
            .when("tcc", CONTACT_TCC_CMY)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        hardness: num("Microhardness H_c", "Frictional heating and conduction", "Pa", 1.0e9)
            .when("tcc", CONTACT_TCC_CMY)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        t_sink: num("Sink temperature (outer faces)", "Frictional heating and conduction", "K", 300.0)
            .when("thermal", TRUE)
            .when("config", CONTACT_SLIDE),
        n_mesh: int("Mesh density", "Mesh", 60)
            .help("Hertz: elements along the contact arc and the block edge (60: a ≈ 2–3 elements per half-width at δ = R/100). Sliding: elements across the base (the upper block gets 1.4× as many, non-matching)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `solid_crack_2d`.
    pub struct SolidCrack2dParams {
        config: choice("Specimen", "Geometry and load", CRACK_CONFIGS, "Centre crack (tension)"),
        b: num("Width b (centre crack: half-width)", "Geometry and load", "m", 1.0),
        h: num("Half-height h", "Geometry and load", "m", 3.0),
        a: num("Crack length a (centre crack: half-length)", "Geometry and load", "m", 0.5),
        sigma: num("Remote tension σ", "Geometry and load", "Pa", 100.0e6),
        e: num("Young's modulus E", "Material", "Pa", 200.0e9),
        nu: num("Poisson's ratio ν", "Material", "-", 0.3),
        alpha: num("Thermal expansion α", "Material", "1/K", 12.0e-6),
        t_ref: num("Reference temperature T_ref", "Material", "K", 293.15),
        plane: choice("Plane state", "Material", PLANES, "Plane strain"),
        thickness: num("Thickness", "Material", "m", 1.0),
        n_rings: int("Rings around the tip", "Mesh and J domains", 22)
            .help("Radial element rings of the spider mesh (graded towards the tip)."),
        n_rays: int("Rays per boundary side", "Mesh and J domains", 14)
            .help("Element rays from the tip to each side of the outer boundary (the side opposite the tip gets 4/7 of them)."),
        r_domain: num("Largest J-domain radius / a", "Mesh and J domains", "-", 0.6)
            .help("Three domains are evaluated: [0.04, 0.2], [0.1, 0.4] and [0.2, 0.6] of this × a / 0.6."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `solid_cohesive_2d`.
    pub struct SolidCohesive2dParams {
        specimen: choice("Specimen", "Specimen", COHESIVE_SPECIMENS, "DCB (mode I)"),
        length: num("Length L (ENF: span)", "Specimen", "m", 0.1),
        arm_h: num("Arm thickness h", "Specimen", "m", 1.5e-3),
        width: num("Width b", "Specimen", "m", 0.02),
        a0: num("Initial crack length a0", "Specimen", "m", 0.03)
            .help("Measured from the loaded end (DCB) or from the left support (ENF)."),
        e11: num("E11 (along the arms)", "Arm material", "Pa", 135.3e9),
        e22: num("E22 (through the thickness)", "Arm material", "Pa", 9.0e9),
        g12: num("G12", "Arm material", "Pa", 5.2e9),
        nu12: num("ν12", "Arm material", "-", 0.24),
        k_pen: num("Penalty stiffness K", "Cohesive law", "Pa/m", 1.0e15)
            .help("About 50 E22 / h or more; very large values slow Newton down."),
        sigma_max: num("Normal strength σmax", "Cohesive law", "Pa", 30.0e6),
        tau_max: num("Shear strength τmax", "Cohesive law", "Pa", 30.0e6),
        g_ic: num("Mode I toughness G_Ic", "Cohesive law", "J/m²", 280.0),
        g_iic: num("Mode II toughness G_IIc", "Cohesive law", "J/m²", 1000.0),
        eta_bk: num("B-K exponent η", "Cohesive law", "-", 2.0),
        t_ref: num("Reference temperature T_ref", "Thermal", "K", 293.15),
        beta_e: num("Modulus thermal softening β_E", "Thermal", "1/K", 5.0e-4),
        beta_g: num("Toughness thermal softening β_G", "Thermal", "1/K", 5.0e-4),
        alpha1: num("Longitudinal CTE α_1", "Thermal", "1/K", 0.5e-6),
        alpha2: num("Transverse CTE α_2", "Thermal", "1/K", 30.0e-6),
        path: choice("Path control", "Path control", COHESIVE_PATHS, "Displacement control (+ viscous η)"),
        viscosity: num("Viscous regularization η", "Path control", "m", 1.0e-7)
            .when("path", COHESIVE_VISC)
            .help("Relaxation length in load-point displacement (m); 0: rate independent. The regularization delays the damage and biases the softening branch upward. Default DCB: displacement control needs η > 0 past the peak; η = 1e-7 m gives a branch error of 3.6–3.8 % (1.9 % with pure arc length), η = 1e-6 m 26–29 %. Keep η below about 1e-4 of the opening at the peak."),
        delta_max: num("Final load-point displacement δ_max", "Path control", "m", 6.0e-3)
            .when("path", COHESIVE_DISP),
        n_steps: int("Displacement steps", "Path control", 120)
            .when("path", COHESIVE_DISP),
        arc_dlambda: num("Initial load increment ΔP", "Path control", "N", 5.0)
            .when("path", COHESIVE_ARC)
            .help("Force-controlled steps in the elastic range."),
        arc_dtau: num("Initial dissipation increment Δτ", "Path control", "J", 2.0e-4)
            .when("path", COHESIVE_ARC)
            .help("About G_c b h / 50."),
        arc_steps: int("Maximum arc-length steps", "Path control", 400)
            .when("path", COHESIVE_ARC),
        arc_iter: int("Target Newton iterations per step", "Path control", 6)
            .when("path", COHESIVE_ARC),
        a_stop: num("Stop at crack length", "Path control", "m", 0.06)
            .when("path", COHESIVE_ARC)
            .help("Crack length (from the loaded end / left support) at which the analysis stops."),
        nx: int("Elements along the length", "Mesh", 200)
            .help("Per arm; the process zone needs about 3 elements or more."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `solid_rve`.
    pub struct SolidRveParams {
        inclusion: choice("Inclusion", "Microstructure", RVE_INCLUSIONS, "Fibres (square array)"),
        vf: num("Inclusion volume fraction", "Microstructure", "-", 0.5)
            .help("Fibres ≤ 0.785, spheres ≤ 0.524 (touching inclusions)."),
        n_vox: int("Voxels per edge", "Microstructure", 16)
            .when("inclusion", RVE_VOXEL)
            .help("n³ voxels, 3(n³) displacement unknowns: 16 → 12 k, 24 → 41 k DOFs. The staircase error of E2 falls about as 1/n."),
        aspect: num("Fibre aspect ratio ℓ/d", "Microstructure", "-", 20.0)
            .when("inclusion", RVE_SHORT),
        a11: num("Orientation a11", "Microstructure", "-", 0.7)
            .when("inclusion", RVE_SHORT),
        a22: num("Orientation a22", "Microstructure", "-", 0.25)
            .when("inclusion", RVE_SHORT),
        closure: choice("Closure of a_ijkl", "Microstructure", RVE_CLOSURES, "Hybrid")
            .when("inclusion", RVE_SHORT),
        em: num("Matrix E", "Phases", "Pa", 3.5e9),
        num_val("num"): num("Matrix ν", "Phases", "-", 0.35),
        km: num("Matrix conductivity", "Phases", "W/(m·K)", 0.2),
        alpha_m: num("Matrix CTE α_m", "Phases", "1/K", 60.0e-6),
        ef: num("Inclusion E", "Phases", "Pa", 72.0e9),
        nuf: num("Inclusion ν", "Phases", "-", 0.22),
        kf: num("Inclusion conductivity", "Phases", "W/(m·K)", 1.0),
        alpha_f: num("Inclusion CTE α_f", "Phases", "1/K", 5.0e-6),
        t_ref: num("Reference temperature T_ref", "Phases", "K", 293.15),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `solid_drape`.
    pub struct SolidDrapeParams {
        surface: choice("Surface", "Surface", DRAPE_SURFACES, "Hemisphere"),
        radius: num("Radius R", "Surface", "m", 0.1),
        length: num("Cylinder length L", "Surface", "m", 0.3)
            .when("surface", DRAPE_CYL),
        n_lat: int("Surface resolution", "Surface", 60)
            .help("Triangles along the meridian (hemisphere) or around the half circumference (cylinder)."),
        cell: num("Yarn cell length d", "Fabric net", "m", 0.00625),
        warp_angle: num("Warp direction at the seed (from x)", "Fabric net", "deg", 0.0),
        max_cells: int("Maximum cells from the seed", "Fabric net", 30),
        angles: text("Ply angles from the warp (deg)", "Laminate", "0, 90, 90, 0")
            .help("Comma-separated, bottom to top."),
        t_ply: num("Ply thickness", "Laminate", "m", 0.25e-3),
        e1: num("Ply E1", "Laminate", "Pa", 147.0e9),
        e2: num("Ply E2", "Laminate", "Pa", 10.3e9),
        g12: num("Ply G12", "Laminate", "Pa", 7.0e9),
        nu12: num("Ply ν12", "Laminate", "-", 0.27),
        alpha1: num("Ply longitudinal CTE α_1", "Laminate", "1/K", -0.9e-6),
        alpha2: num("Ply transverse CTE α_2", "Laminate", "1/K", 27.0e-6),
        t_ref: num("Reference temperature T_ref", "Laminate", "K", 293.15),
        thickness_corr: boolean("Thicken sheared plies (1/cos γ)", "Laminate", true),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `solid_cure`.
    pub struct SolidCureParams {
        a1: num("A1", "Kinetics (Kamal-Sourour)", "1/s", 1.0e5),
        e1: num("E1", "Kinetics (Kamal-Sourour)", "J/mol", 70.0e3),
        a2: num("A2", "Kinetics (Kamal-Sourour)", "1/s", 2.0e5),
        e2: num("E2", "Kinetics (Kamal-Sourour)", "J/mol", 60.0e3),
        m: num("Exponent m", "Kinetics (Kamal-Sourour)", "-", 0.5),
        n: num("Exponent n", "Kinetics (Kamal-Sourour)", "-", 1.5),
        diff_c: num("Diffusion coefficient C (0: off)", "Kinetics (Kamal-Sourour)", "-", 30.0),
        alpha_c0: num("Critical cure α_c0", "Kinetics (Kamal-Sourour)", "-", -1.5),
        alpha_ct: num("Critical cure slope α_cT", "Kinetics (Kamal-Sourour)", "1/K", 5.5e-3)
            .help("Critical degree of cure α_c = α_c0 + α_cT T at which diffusion takes over."),
        alpha0: num("Initial degree of cure", "Kinetics (Kamal-Sourour)", "-", 0.0),
        mode: choice("Temperature history", "Temperature", CURE_MODES, "Ramp and hold"),
        t0: num("Initial (isothermal) temperature T0", "Temperature", "K", 293.15),
        ramp: num("Heating rate", "Temperature", "K/s", 2.0 / 60.0)
            .when("mode", CURE_RAMP),
        t_hold: num("Hold temperature", "Temperature", "K", 450.0)
            .when("mode", CURE_RAMP),
        h_r: num("Reaction heat H_r", "Temperature", "J/kg", 4.0e5)
            .when("mode", CURE_ADIA),
        cp: num("Specific heat c_p", "Temperature", "J/(kg·K)", 1500.0)
            .when("mode", CURE_ADIA),
        tg0: num("Tg of the uncured resin", "Resin properties", "K", 258.0),
        tg_inf: num("Tg of the fully cured resin", "Resin properties", "K", 483.0),
        lambda_tg: num("DiBenedetto λ", "Resin properties", "-", 0.4),
        e_0: num("Modulus before gelation E0", "Resin properties", "Pa", 1.0e6),
        e_inf: num("Modulus fully cured E∞", "Resin properties", "Pa", 3.5e9),
        alpha_gel: num("Gel point α_gel", "Resin properties", "-", 0.5),
        alpha_diff: num("End of the modulus build-up α_diff", "Resin properties", "-", 0.95),
        gamma_chile: num("CHILE curvature γ", "Resin properties", "-", 0.0),
        v_sh: num("Total volumetric shrinkage V_sh", "Resin properties", "-", 0.06),
    }
}
