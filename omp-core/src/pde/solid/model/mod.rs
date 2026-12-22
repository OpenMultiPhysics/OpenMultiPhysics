//! Model components of the solid structural toolkit (`solid_*` kinds): each wraps one capability of
//! [`crate::pde::solid`] on built-in, parameterized specimens, so that it can be set up, run and
//! inspected from the model map, the command line and the MCP tools like the other components.
//!
//! | kind | capability | studies |
//! |---|---|---|
//! | `solid_elastic_2d` | plane elasticity: plate with a hole (+ submodel), ring sector (cyclic symmetry modes) | Static, Modal |
//! | `solid_contact_2d` | mortar contact: Hertz cylinder, sliding blocks with friction, frictional heating and contact conductance | Static |
//! | `solid_crack_2d` | LEFM: J integral and interaction integral (K_I, K_II) of centre / edge cracks | Static |
//! | `solid_cohesive_2d` | cohesive-zone delamination of DCB / ENF specimens, displacement or arc-length control | Static |
//! | `solid_rve` | periodic voxel RVE homogenization and short-fibre Mori–Tanaka | Static |
//! | `solid_drape` | fishnet draping of a woven ply over a hemisphere / cylinder, draped ABD | Static |
//! | `solid_cure` | Kamal–Sourour cure kinetics, Tg, CHILE modulus, chemical shrinkage | Transient |
//!
//! The components run on their own (no interfaces, no Chrono system), like `pde_field_2d` and
//! `fvm_flow_2d`. Results: metrics (with the analytic reference of each specimen), channels (one sample
//! in Static studies, one per output time in Transient ones), curves and node fields for the Fields
//! view.

mod cohesive;
mod contact;
mod crack;
mod cure;
mod drape;
mod elastic;
pub mod params;
mod rve;

pub use params::{
    SolidCohesive2dParams, SolidContact2dParams, SolidCrack2dParams, SolidCureParams, SolidDrapeParams,
    SolidElastic2dParams, SolidRveParams,
};

use super::mat::{D2, PlaneKind};
use super::mesh2d::{ElemKind, Mesh2d};
use super::solid2d::Solid2d;
use crate::comp_def::{CompDef, Domain, InterfaceDef, Physics, Side, interface};
use crate::issue::Issue;
use crate::model::{Component, Project, StudyKind};
use crate::params::P;
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain};
use crate::validate::analysis_map;
use std::sync::atomic::{AtomicBool, Ordering};

pub const ELASTIC: &str = "solid_elastic_2d";
pub const CONTACT: &str = "solid_contact_2d";
pub const CRACK: &str = "solid_crack_2d";
pub const COHESIVE: &str = "solid_cohesive_2d";
pub const RVE: &str = "solid_rve";
pub const DRAPE: &str = "solid_drape";
pub const CURE: &str = "solid_cure";
/// All component kinds of the toolkit.
pub const KINDS: &[&str] = &[ELASTIC, CONTACT, CRACK, COHESIVE, RVE, DRAPE, CURE];

/// Plane state choice shared by the 2D components.
pub(crate) const PLANES: &[&str] = &["Plane stress", "Plane strain"];

pub fn is_solid(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_solid(p: &Project) -> bool {
    p.components.iter().any(|c| is_solid(&c.kind))
}

/// Whether the model is driven exclusively by solid-toolkit components (standalone or wired to
/// `fe_solid` / `fe_shell` parts, mechanical BCs/loads, and thermal boundaries on the model map).
pub fn solid_only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, is_solid)
}

/// Optional model-map interfaces shared by all 7 `solid_*` analysis components.
pub(crate) fn part_interfaces() -> Vec<InterfaceDef> {
    vec![interface("part", Domain::Mech, false, Side::Left), interface("thermal", Domain::Heat, false, Side::Bottom)]
}

/// Evaluates a connected thermal boundary temperature [K] wired to `part` or `thermal`, if any.
pub(crate) fn map_temp(p: &P) -> Option<f64> {
    analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part", "thermal"],
        &["temperature_bc", "th_temperature", "convection_bc", "th_convection"],
    )
    .iter()
    .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
}

/// Library definitions.
pub fn defs() -> Vec<CompDef> {
    let mut list =
        vec![elastic::def(), contact::def(), crack::def(), cohesive::def(), rve::def(), drape::def(), cure::def()];
    for d in &mut list {
        for p in &mut d.params {
            if p.help.is_empty()
                && let Some(h) = param_help_text(d.kind, p.key)
            {
                p.help = h;
            }
        }
    }
    list
}

/// Inline help text for `solid_*` parameters whose submodule `def()` does not specify one.
fn param_help_text(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        // solid_cohesive_2d
        (COHESIVE, "specimen") => {
            "Delamination test geometry: DCB (mode I opening of two cantilever arms) or ENF (mode II three-point bending with pre-crack contact)."
        }
        (COHESIVE, "t_ref") => {
            "Reference temperature T_ref [K] at which the nominal arm moduli and fracture toughnesses apply when a thermal boundary is wired."
        }
        (COHESIVE, "beta_e") => {
            "Linear thermal softening coefficient β_E [1/K] scaling arm moduli E(T) = E_ref·max(0.1, 1 − β_E·(T − T_ref)) when a thermal boundary is wired."
        }
        (COHESIVE, "beta_g") => {
            "Linear thermal softening coefficient β_G [1/K] scaling fracture toughness G_c(T) = G_c,ref·max(0.1, 1 − β_G·(T − T_ref)) (and strengths by √(s_E·s_G) to preserve cohesive zone length) when a thermal boundary is wired."
        }
        (COHESIVE, "alpha1") => {
            "Longitudinal (fibre-direction) thermal expansion coefficient α_1 of the composite arms [1/K]."
        }
        (COHESIVE, "alpha2") => {
            "Transverse (through-thickness) thermal expansion coefficient α_2 of the composite arms [1/K]."
        }
        (COHESIVE, "length") => "Total specimen length (DCB) or three-point bending support span (ENF) [m].",
        (COHESIVE, "arm_h") => "Thickness of each laminate arm above and below the cohesive mid-plane [m].",
        (COHESIVE, "width") => "Out-of-plane specimen width b used to scale forces and fracture energy [m].",
        (COHESIVE, "e11") => "Longitudinal Young's modulus along the arm axis (fibre direction) [Pa].",
        (COHESIVE, "e22") => {
            "Transverse through-thickness Young's modulus perpendicular to the cohesive interface [Pa]."
        }
        (COHESIVE, "g12") => "In-plane shear modulus of the orthotropic arm material [Pa].",
        (COHESIVE, "nu12") => "Major Poisson's ratio coupling axial extension to through-thickness contraction [-].",
        (COHESIVE, "sigma_max") => {
            "Peak normal (mode I) cohesive traction at damage initiation [Pa]. Lower values lengthen the cohesive process zone."
        }
        (COHESIVE, "tau_max") => "Peak shear (mode II) cohesive traction at damage initiation [Pa].",
        (COHESIVE, "g_ic") => {
            "Mode I critical energy release rate (area under the normal traction-separation law) [J/m²]."
        }
        (COHESIVE, "g_iic") => {
            "Mode II critical energy release rate (area under the shear traction-separation law) [J/m²]."
        }
        (COHESIVE, "eta_bk") => {
            "Benzeggagh-Kenane mixed-mode fracture exponent η governing G_c = G_Ic + (G_IIc − G_Ic) B^η [-]. Typical values for polymer composites lie in 1.5–3.0."
        }
        (COHESIVE, "path") => {
            "Nonlinear continuation scheme: displacement control with viscous regularization, dissipation-based arc length for snap-back, or arc length combined with viscous regularization."
        }
        (COHESIVE, "delta_max") => {
            "Final prescribed load-point opening (DCB) or mid-span deflection (ENF) for displacement control [m]."
        }
        (COHESIVE, "n_steps") => {
            "Number of uniform load increments to reach δ_max under displacement control (step halving is applied automatically if Newton fails)."
        }
        (COHESIVE, "arc_steps") => "Maximum number of dissipation arc-length increments before stopping.",
        (COHESIVE, "arc_iter") => {
            "Target Newton-Raphson iterations per arc-length step; the dissipation increment Δτ adapts up or down around this target."
        }

        // solid_contact_2d
        (CONTACT, "config") => {
            "Contact benchmark geometry: quarter cylinder pressed onto a block (checked against Hertz line contact) or an upper block pressed and dragged across a base."
        }
        (CONTACT, "radius") => {
            "Radius R of the contacting quarter cylinder in the Hertz line-contact configuration [m]."
        }
        (CONTACT, "width") => {
            "Horizontal contact width L shared by the upper block and the base in the sliding configuration [m]."
        }
        (CONTACT, "h_top") => "Height H1 of the upper sliding block [m].",
        (CONTACT, "h_base") => "Height H2 of the stationary base block [m].",
        (CONTACT, "pressure") => {
            "Uniform compressive normal pressure p applied to the top face of the upper block [Pa]."
        }
        (CONTACT, "e1") => {
            "Young's modulus of body 1 (cylinder or upper block) [Pa]. Falls back to a connected FE part if left at default."
        }
        (CONTACT, "nu1") => "Poisson's ratio of body 1 (cylinder or upper block), in (−1, 0.5) [-].",
        (CONTACT, "e2") => "Young's modulus of body 2 (lower block or base) [Pa].",
        (CONTACT, "nu2") => "Poisson's ratio of body 2 (lower block or base), in (−1, 0.5) [-].",
        (CONTACT, "plane") => {
            "2D constitutive assumption: Plane strain (ε_zz = 0, long cylinders/blocks) or Plane stress (σ_zz = 0, thin plates)."
        }
        (CONTACT, "thickness") => {
            "Out-of-plane thickness used to scale total contact forces and heat transfer rates [m]."
        }
        (CONTACT, "mode") => {
            "Tangential interface law: Frictionless (zero shear traction), Coulomb friction (|t_t| ≤ μ p_n), or Tied (bonded, zero relative slip)."
        }
        (CONTACT, "mu") => {
            "Coulomb friction coefficient μ ≥ 0 governing stick-slip transition and frictional heating Q = μ p v [-]."
        }
        (CONTACT, "thermal") => {
            "Enables steady-state frictional heat generation at the sliding interface and coupled heat conduction across both bodies."
        }
        (CONTACT, "speed") => {
            "Relative sliding speed v used to compute frictional heat generation per unit area q = μ p v [m/s]."
        }
        (CONTACT, "k1") => "Thermal conductivity of body 1 (upper block) [W/(m·K)].",
        (CONTACT, "rho1") => {
            "Mass density of body 1, used in the thermal effusivity e1 = √(k1 ρ1 c_p1) for Blok heat partitioning [kg/m³]."
        }
        (CONTACT, "cp1") => {
            "Specific heat capacity of body 1, used in the thermal effusivity e1 = √(k1 ρ1 c_p1) [J/(kg·K)]."
        }
        (CONTACT, "k2") => "Thermal conductivity of body 2 (base) [W/(m·K)].",
        (CONTACT, "rho2") => {
            "Mass density of body 2, used in the thermal effusivity e2 = √(k2 ρ2 c_p2) for Blok heat partitioning [kg/m³]."
        }
        (CONTACT, "cp2") => {
            "Specific heat capacity of body 2, used in the thermal effusivity e2 = √(k2 ρ2 c_p2) [J/(kg·K)]."
        }
        (CONTACT, "partition") => {
            "Rule splitting interface frictional heat between body 1 and body 2: Blok thermal effusivity ratio e1/(e1 + e2) or a fixed fraction."
        }
        (CONTACT, "f_upper") => {
            "Fraction of interface frictional heat directed into body 1 when using a given partition, in [0, 1] [-]."
        }
        (CONTACT, "tcc") => {
            "Thermal contact conductance model across the interface: None (insulated), constant h_c, or pressure-dependent Cooper-Mikic-Yovanovich."
        }
        (CONTACT, "h_c") => {
            "Constant interfacial thermal contact conductance h linking heat flux to the temperature jump q = h ΔT [W/(m²·K)]."
        }
        (CONTACT, "slope") => {
            "Effective mean absolute surface asperity slope m in the Cooper-Mikic-Yovanovich conductance correlation [-]."
        }
        (CONTACT, "roughness") => {
            "Effective RMS surface roughness σ in the Cooper-Mikic-Yovanovich conductance correlation [m]."
        }
        (CONTACT, "hardness") => {
            "Microhardness H_c of the softer contacting surface in the Cooper-Mikic-Yovanovich correlation [Pa]."
        }
        (CONTACT, "t_sink") => {
            "Fixed heat-sink temperature prescribed on the top of the upper block and bottom of the base [K]."
        }

        // solid_crack_2d
        (CRACK, "config") => {
            "Cracked plate geometry under remote tension: Centre crack (quarter-symmetry model of crack 2a in width 2b) or Edge crack (half-symmetry model of crack a in width b)."
        }
        (CRACK, "b") => {
            "Plate half-width (centre crack, full width 2b) or full width (edge crack) [m]. Must exceed crack length a."
        }
        (CRACK, "h") => {
            "Plate half-height h measured from the crack plane to the remotely loaded edge [m]. Standard handbook references assume h/b ≥ 1 (h/b ≥ 3 for centre crack)."
        }
        (CRACK, "a") => {
            "Crack half-length (centre crack, total 2a) or edge-crack depth [m]. Must be strictly smaller than b."
        }
        (CRACK, "sigma") => "Uniform remote tensile traction σ applied along the top edge y = h [Pa].",
        (CRACK, "e") => {
            "Isotropic Young's modulus E of the cracked plate [Pa]. Falls back to a connected FE part if left at default."
        }
        (CRACK, "nu") => "Isotropic Poisson's ratio ν of the cracked plate, in (−1, 0.5) [-].",
        (CRACK, "plane") => {
            "2D stress state: Plane strain (thick plates, E′ = E/(1 − ν²)) or Plane stress (thin sheets, E′ = E)."
        }
        (CRACK, "thickness") => "Out-of-plane plate thickness used to scale nodal forces and stored strain energy [m].",
        (CRACK, "alpha") => {
            "Isotropic thermal expansion coefficient α [1/K] driving thermoelastic expansion ε_th = α·(T − T_ref) (plane stress) or (1 + ν)·α·(T − T_ref) (plane strain) when a thermal boundary is wired. Falls back to a connected FE part if left at default."
        }
        (CRACK, "t_ref") => {
            "Stress-free reference temperature T_ref [K] for thermoelastic strain when a thermal boundary is wired."
        }

        // solid_cure
        (CURE, "a1") => {
            "Pre-exponential frequency factor A1 of the n-th order Arrhenius rate constant k1 = A1 exp(−E1/(RT)) [1/s]."
        }
        (CURE, "e1") => "Activation energy E1 of the n-th order rate constant k1 [J/mol].",
        (CURE, "a2") => {
            "Pre-exponential frequency factor A2 of the autocatalytic Arrhenius rate constant k2 = A2 exp(−E2/(RT)) [1/s]. Set 0 for pure n-th order kinetics."
        }
        (CURE, "e2") => "Activation energy E2 of the autocatalytic rate constant k2 [J/mol].",
        (CURE, "m") => "Autocatalytic reaction order exponent m in (k1 + k2 α^m)(1 − α)^n [-].",
        (CURE, "n") => "Reaction order exponent n in (k1 + k2 α^m)(1 − α)^n [-].",
        (CURE, "diff_c") => {
            "Diffusion-control sharpness parameter C in 1/[1 + exp(C(α − α_c(T)))] [-]. Set 0 to disable diffusion-limited vitrification."
        }
        (CURE, "alpha_c0") => {
            "Intercept α_c0 of the critical diffusion-control cure degree α_c(T) = α_c0 + α_cT T [-]."
        }
        (CURE, "alpha0") => "Initial degree of cure α(t = 0) at the start of the cycle, in [0, 1] [-].",
        (CURE, "mode") => {
            "Thermal boundary regime: Isothermal at T0, linear Ramp and hold to T_hold, or Adiabatic self-heating (c_p dT/dt = H_r dα/dt)."
        }
        (CURE, "t0") => "Initial resin temperature (or constant temperature in Isothermal mode) [K].",
        (CURE, "ramp") => "Constant heating (or cooling) ramp rate from T0 to T_hold in Ramp and hold mode [K/s].",
        (CURE, "t_hold") => "Target dwell temperature maintained once the ramp reaches it in Ramp and hold mode [K].",
        (CURE, "h_r") => {
            "Total exothermic heat of reaction per unit resin mass released between α = 0 and α = 1 [J/kg]."
        }
        (CURE, "cp") => {
            "Resin specific heat capacity used to compute adiabatic temperature rise ΔT = (H_r/c_p) Δα [J/(kg·K)]."
        }
        (CURE, "tg0") => "Glass transition temperature of the uncured resin (α = 0) in the DiBenedetto relation [K].",
        (CURE, "tg_inf") => {
            "Glass transition temperature of the fully cured resin (α = 1) in the DiBenedetto relation [K]."
        }
        (CURE, "lambda_tg") => {
            "DiBenedetto curvature parameter λ = Δc_p∞ / Δc_p0 controlling Tg(α) nonlinearity, in (0, 1] [-]."
        }
        (CURE, "e_0") => "Uncured / rubbery resin elastic modulus below the gel point α_gel in the CHILE model [Pa].",
        (CURE, "e_inf") => "Fully cured glassy resin elastic modulus reached at α_diff in the CHILE model [Pa].",
        (CURE, "alpha_gel") => {
            "Degree of cure at gelation α_gel where resin stiffness begins to develop, in [0, 1) [-]."
        }
        (CURE, "alpha_diff") => "Degree of cure α_diff where the CHILE modulus reaches E∞ (must exceed α_gel) [-].",
        (CURE, "gamma_chile") => {
            "CHILE modulus build-up curvature parameter γ (0 gives linear hardening between α_gel and α_diff) [-]."
        }
        (CURE, "v_sh") => {
            "Total volumetric cure shrinkage V_sh from α = 0 to α = 1; gives isotropic linear strain (1 − V_sh α)^(1/3) − 1 [-]."
        }

        // solid_drape
        (DRAPE, "surface") => {
            "Tool surface geometry over which the woven fabric net is kinematically draped: doubly curved Hemisphere or developable Half cylinder."
        }
        (DRAPE, "radius") => "Radius R of the hemispherical dome or half-cylinder tool surface [m].",
        (DRAPE, "length") => "Axial length L of the half-cylinder tool surface along the x axis [m].",
        (DRAPE, "cell") => {
            "Inextensible yarn spacing (pin-jointed fishnet cell edge length d) between adjacent warp/weft intersections [m]."
        }
        (DRAPE, "warp_angle") => {
            "Initial orientation of the warp yarn generator at the seed point, measured counterclockwise from the x axis [deg]."
        }
        (DRAPE, "max_cells") => {
            "Maximum number of fishnet yarn cells marched outward in each direction from the seed point."
        }
        (DRAPE, "t_ply") => "Nominal unsheared thickness of each ply in the laminate layup [m].",
        (DRAPE, "e1") => "Longitudinal Young's modulus of a single ply along its fibre direction [Pa].",
        (DRAPE, "e2") => "Transverse Young's modulus of a single ply perpendicular to its fibre direction [Pa].",
        (DRAPE, "g12") => "In-plane shear modulus of a single ply [Pa].",
        (DRAPE, "nu12") => "Major in-plane Poisson's ratio of a single ply [-].",
        (DRAPE, "thickness_corr") => {
            "Scales local ply thickness by 1/cos(γ) to conserve yarn volume as the woven fabric shears by angle γ."
        }
        (DRAPE, "alpha1") => {
            "Ply longitudinal (fibre-direction) thermal expansion coefficient α_1 [1/K] used in CLT thermal force/moment resultants N^T, M^T when a thermal boundary is wired."
        }
        (DRAPE, "alpha2") => {
            "Ply transverse thermal expansion coefficient α_2 [1/K] used in CLT thermal force/moment resultants N^T, M^T when a thermal boundary is wired."
        }
        (DRAPE, "t_ref") => {
            "Stress-free reference temperature T_ref [K] for CLT thermal resultants N^T, M^T when a thermal boundary is wired."
        }

        // solid_elastic_2d
        (ELASTIC, "hole_r") => {
            "Radius r of the central circular hole in the square plate 2w × 2w [m]. Must be strictly less than half-width w."
        }
        (ELASTIC, "r_in") => {
            "Inner radius of the cyclically symmetric ring sector [m]. Must be positive and strictly less than r_out."
        }
        (ELASTIC, "r_out") => "Outer radius of the cyclically symmetric ring sector [m].",
        (ELASTIC, "n_sectors") => "Number of identical sectors N forming the full 360° ring (sector angle α = 2π/N).",
        (ELASTIC, "e") => "Isotropic Young's modulus E [Pa]. Falls back to a connected FE part if left at default.",
        (ELASTIC, "nu") => {
            "Isotropic Poisson's ratio ν, in (−1, 0.5) [-]. Falls back to a connected FE part if left at default."
        }
        (ELASTIC, "plane") => {
            "2D elasticity state: Plane stress (thin plate/ring, σ_zz = 0) or Plane strain (long cylinder, ε_zz = 0)."
        }
        (ELASTIC, "thickness") => "Out-of-plane thickness scaling nodal forces, stiffness, and modal mass [m].",
        (ELASTIC, "element") => {
            "2D quadrilateral finite element order: Q8 (8-node quadratic, higher stress accuracy) or Q4 (4-node bilinear)."
        }
        (ELASTIC, "n_t") => {
            "Number of elements along the 90° hole arc (plate) or circumferentially across one sector (ring)."
        }
        (ELASTIC, "n_r") => {
            "Number of elements in the radial direction (graded toward the hole for the plate, uniform across the ring wall)."
        }
        (ELASTIC, "submodel") => {
            "Solves a refined local O-grid submodel around the hole driven by interpolated cut-boundary displacements from the global mesh."
        }
        (ELASTIC, "cut_ratio") => {
            "Ratio of the submodel cut-boundary radius to the hole radius r [-]. Values around 3 keep the cut in the accurate global region."
        }
        (ELASTIC, "alpha") => {
            "Isotropic thermal expansion coefficient α [1/K] driving thermoelastic expansion when a thermal boundary is wired. Falls back to a connected FE part if left at default."
        }
        (ELASTIC, "t_ref") => {
            "Stress-free reference temperature T_ref [K] for thermoelastic strain when a thermal boundary is wired."
        }

        // solid_rve
        (RVE, "inclusion") => {
            "Composite microstructure: periodic voxel RVE (square-array fibres, cubic-array spheres, or layers) or analytic Mori-Tanaka short fibres."
        }
        (RVE, "aspect") => {
            "Short-fibre length-to-diameter aspect ratio ℓ/d used in the spheroidal Eshelby tensor (ℓ/d = 1 is spherical, ℓ/d → ∞ approaches continuous fibres) [-]."
        }
        (RVE, "a11") => {
            "Principal component a11 of the second-order fibre orientation tensor along x (must satisfy a11 ≥ 0 and a11 + a22 ≤ 1) [-]."
        }
        (RVE, "a22") => {
            "Principal component a22 of the second-order fibre orientation tensor along y; a33 = 1 − a11 − a22 follows from unit trace [-]."
        }
        (RVE, "closure") => {
            "Closure approximation reconstructing the fourth-order orientation tensor a_ijkl from a_ij: Hybrid (Advani-Tucker), Linear, or Quadratic."
        }
        (RVE, "em") => "Isotropic Young's modulus of the continuous matrix phase [Pa].",
        (RVE, "num") => "Isotropic Poisson's ratio of the matrix phase, in (−1, 0.5) [-].",
        (RVE, "km") => "Isotropic thermal conductivity of the matrix phase [W/(m·K)].",
        (RVE, "ef") => "Isotropic Young's modulus of the reinforcement / inclusion phase [Pa].",
        (RVE, "nuf") => "Isotropic Poisson's ratio of the reinforcement / inclusion phase, in (−1, 0.5) [-].",
        (RVE, "kf") => "Isotropic thermal conductivity of the reinforcement / inclusion phase [W/(m·K)].",
        (RVE, "alpha_m") => {
            "Isotropic thermal expansion coefficient α_m of the matrix phase [1/K], used in Levin's exact two-phase effective CTE homogenization."
        }
        (RVE, "alpha_f") => {
            "Isotropic thermal expansion coefficient α_f of the inclusion phase [1/K], used in Levin's exact two-phase effective CTE homogenization."
        }
        (RVE, "t_ref") => {
            "Stress-free reference temperature T_ref [K] for homogenized macroscopic thermal strain ε_th = α_eff·(T − T_ref) and clamped thermal stress σ_th = −C_eff·ε_th when a thermal boundary is wired."
        }

        _ => return None,
    })
}

/// Physics groups of a kind (library filter).
pub fn physics(kind: &str) -> Vec<Physics> {
    match kind {
        CONTACT => vec![Physics::Mechanics, Physics::Thermal],
        CURE => vec![Physics::Chemistry, Physics::Thermal, Physics::Mechanics],
        _ => vec![Physics::Mechanics],
    }
}

/// Model-reference notes (docs).
pub fn notes(kind: &str) -> &'static str {
    match kind {
        ELASTIC => elastic::NOTES,
        CONTACT => contact::NOTES,
        CRACK => crack::NOTES,
        COHESIVE => cohesive::NOTES,
        RVE => rve::NOTES,
        DRAPE => drape::NOTES,
        CURE => cure::NOTES,
        _ => "",
    }
}

/// Studies each kind runs in.
fn studies(kind: &str) -> &'static [StudyKind] {
    match kind {
        ELASTIC => &[StudyKind::Static, StudyKind::Modal],
        CURE => &[StudyKind::Transient],
        _ => &[StudyKind::Static],
    }
}

/// Runs every solid-toolkit component of the model for `case`, writing metrics, channels, curves and
/// fields into `res`.
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_solid(&c.kind)).collect();
    let study = project.study.kind;
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        if !studies(&comp.kind).contains(&study) {
            return Err(format!("{}: the {study:?} study does not apply (use {:?})", comp.name, studies(&comp.kind)));
        }
        let p = P { comp, project, case };
        let mut out = Out { res: &mut *res, comp: comp.name.clone() };
        let t0 = std::time::Instant::now();
        let mut sub = |f: f32| progress((i as f32 + f.clamp(0.0, 1.0)) / n as f32);
        match comp.kind.as_str() {
            ELASTIC => elastic::run(&p, study, &mut out, cancel, log)?,
            CONTACT => contact::run(&p, &mut out, log)?,
            CRACK => crack::run(&p, &mut out, log)?,
            COHESIVE => cohesive::run(&p, &mut out, cancel, &mut sub, log)?,
            RVE => rve::run(&p, &mut out, log)?,
            DRAPE => drape::run(&p, &mut out, log)?,
            CURE => cure::run(&p, &mut out, log)?,
            _ => {}
        }
        log(format!("{}: finished in {:.2} s", comp.name, t0.elapsed().as_secs_f64()));
    }
    progress(1.0);
    Ok(())
}

/// Model rules of the solid-toolkit components.
pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_solid(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    if !solid_only(project) {
        for c in &comps {
            out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "solid-toolkit analysis component coexists with other physics and will run as a companion standalone analysis (outputs merged into the case result)".into() });
        }
        return;
    }
    let study = project.study.kind;
    for c in comps {
        let mut v = Checks { out: &mut *out, id: c.id };
        if !studies(&c.kind).contains(&study) {
            v.err(format!(
                "needs a {} study",
                studies(&c.kind).iter().map(|s| format!("{s:?}")).collect::<Vec<_>>().join(" or ")
            ));
            continue;
        }
        let p = P { comp: c, project, case: 0 };
        match c.kind.as_str() {
            ELASTIC => elastic::validate(&p, study, &mut v),
            CONTACT => contact::validate(&p, &mut v),
            CRACK => crack::validate(&p, &mut v),
            COHESIVE => cohesive::validate(&p, &mut v),
            RVE => rve::validate(&p, &mut v),
            DRAPE => drape::validate(&p, &mut v),
            CURE => cure::validate(&p, project, &mut v),
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------ helpers

/// Issue collector of one component.
pub(crate) struct Checks<'a> {
    out: &'a mut Vec<Issue>,
    id: u32,
}

impl Checks<'_> {
    pub fn err(&mut self, msg: String) {
        self.out.push(Issue { error: true, comp: Some(self.id), conn: None, msg });
    }
    pub fn warn(&mut self, msg: String) {
        self.out.push(Issue { error: false, comp: Some(self.id), conn: None, msg });
    }
    /// Error unless every attribute in `keys` is a finite number > 0.
    pub fn positive(&mut self, p: &P, keys: &[&str]) {
        for &k in keys {
            match p.num(k) {
                Ok(v) if v > 0.0 && v.is_finite() => {}
                Ok(v) => self.err(format!("'{k}' must be positive (is {v})")),
                Err(e) => self.err(e),
            }
        }
    }
    /// Error unless `key` lies in [lo, hi].
    pub fn range(&mut self, p: &P, key: &str, lo: f64, hi: f64) {
        match p.num(key) {
            Ok(v) if v >= lo && v <= hi => {}
            Ok(v) => self.err(format!("'{key}' must lie in [{lo}, {hi}] (is {v})")),
            Err(e) => self.err(e),
        }
    }
}

/// Validates that a typed numeric parameter is finite and > 0.
pub(crate) fn check_pos(comp: &str, key: &str, v: f64) -> Result<f64, String> {
    if v > 0.0 && v.is_finite() { Ok(v) } else { Err(format!("{comp}: '{key}' must be positive")) }
}

/// Clamps a typed integer parameter into `[lo, hi]`.
pub(crate) fn clamp_count(v: i64, lo: usize, hi: usize) -> usize {
    (v.max(0) as usize).clamp(lo, hi)
}

pub(crate) fn plane_of(choice: &str) -> PlaneKind {
    if choice == PLANES[1] { PlaneKind::Strain } else { PlaneKind::Stress }
}

/// Result writer of one component.
pub(crate) struct Out<'a> {
    pub res: &'a mut CaseResult,
    pub comp: String,
}

impl Out<'_> {
    pub fn metric(&mut self, name: impl Into<String>, v: f64, unit: &str) {
        self.res.metrics.push((self.comp.clone(), name.into(), v, unit.to_string()));
    }
    /// Channel with one sample (Static study).
    pub fn scalar(&mut self, name: &str, unit: &str, v: f64) {
        if self.res.time.is_empty() {
            self.res.time = vec![0.0];
        }
        let n = self.res.time.len();
        self.res.channels.push(ChannelMeta { comp: self.comp.clone(), name: name.into(), unit: unit.into() });
        self.res.data.push(vec![v; n]);
    }
    /// Metric and one-sample channel.
    pub fn both(&mut self, name: &str, unit: &str, v: f64) {
        self.metric(name, v, unit);
        self.scalar(name, unit, v);
    }
    /// Time-series channel sampled at `t` (resampled onto the result time base if it differs).
    pub fn series(&mut self, name: &str, unit: &str, t: &[f64], y: &[f64]) {
        if self.res.time.is_empty() {
            self.res.time = t.to_vec();
        }
        let data: Vec<f64> = self.res.time.iter().map(|&tt| interp(t, y, tt)).collect();
        self.res.channels.push(ChannelMeta { comp: self.comp.clone(), name: name.into(), unit: unit.into() });
        self.res.data.push(data);
    }
    pub fn curve(&mut self, name: impl Into<String>, x_name: &str, x_unit: &str, unit: &str, x: Vec<f64>, y: Vec<f64>) {
        if x.len() < 2 {
            return;
        }
        self.res.curves.push(Curve {
            comp: self.comp.clone(),
            name: name.into(),
            x_name: x_name.into(),
            x_unit: x_unit.into(),
            unit: unit.into(),
            x,
            y,
            log_x: false,
            log_y: false,
            domain: CurveDomain::Other,
        });
    }
    /// Node fields on a display mesh, one frame per entry of `axis` (Static: [0]; Modal: frequencies).
    pub fn fields(&mut self, fm: &FieldMesh, axis: &[f64], frames: &[Vec<NodeField>], prefix: &str) {
        let Some(first) = frames.first() else { return };
        let nodes_2d: Vec<[f32; 2]> = fm.verts.iter().map(|v| [v[0], v[1]]).collect();
        let outline: Vec<[[f32; 2]; 2]> = fm.lines.iter().map(|l| [[l[0][0], l[0][1]], [l[1][0], l[1][1]]]).collect();
        let is_modal = axis.len() > 1 && axis.iter().any(|&a| a > 0.0);
        let axis_kind = if axis.len() <= 1 { "" } else if is_modal { "mode" } else { "t" };
        for (k, f) in first.iter().enumerate() {
            let pde_frames: Vec<crate::pde::field2d::PdeFrame> = frames
                .iter()
                .enumerate()
                .map(|(fi, fr)| {
                    let t = axis.get(fi).copied().unwrap_or(fi as f64);
                    let label = if axis.len() <= 1 {
                        String::new()
                    } else if is_modal {
                        format!("mode {} ({t:.2} Hz)", fi + 1)
                    } else {
                        format!("t = {t:.4}")
                    };
                    crate::pde::field2d::PdeFrame {
                        t,
                        label,
                        values: fr[k].values.iter().map(|&v| v as f32).collect(),
                    }
                })
                .collect();
            self.res.pde_fields.push(crate::pde::field2d::PdeFieldViz {
                comp: self.comp.clone(),
                field: format!("{prefix}{}", f.name),
                unit: f.unit.into(),
                axis: axis_kind.into(),
                nodes: nodes_2d.clone(),
                tris: fm.tris.clone(),
                outline: outline.clone(),
                frames: pde_frames,
            });
        }
    }
}

/// Linear interpolation of (t, y) at `x` (clamped at the ends).
pub(crate) fn interp(t: &[f64], y: &[f64], x: f64) -> f64 {
    if t.is_empty() {
        return f64::NAN;
    }
    if x <= t[0] {
        return y[0];
    }
    for i in 1..t.len() {
        if x <= t[i] {
            let w = if t[i] > t[i - 1] { (x - t[i - 1]) / (t[i] - t[i - 1]) } else { 1.0 };
            return y[i - 1] + w * (y[i] - y[i - 1]);
        }
    }
    *y.last().unwrap()
}

/// One node field of a frame.
pub(crate) struct NodeField {
    pub name: String,
    pub unit: &'static str,
    pub values: Vec<f64>,
}

pub(crate) fn nf(name: impl Into<String>, unit: &'static str, values: Vec<f64>) -> NodeField {
    NodeField { name: name.into(), unit, values }
}

/// Display triangles and outline of a mesh.
pub(crate) struct FieldMesh {
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub lines: Vec<[[f32; 3]; 2]>,
    #[allow(dead_code)]
    pub points: Vec<[f32; 3]>,
}

impl FieldMesh {
    /// Q4 elements as two triangles, Q8 as six (through the mid-side nodes); boundary edges as lines.
    pub fn from_mesh2d(m: &Mesh2d) -> FieldMesh {
        let verts: Vec<[f32; 3]> = m.nodes.iter().map(|q| [q[0] as f32, q[1] as f32, 0.0]).collect();
        let mut tris = Vec::with_capacity(6 * m.elems.len());
        for e in &m.elems {
            let t = |a: usize, b: usize, c: usize| [e[a] as u32, e[b] as u32, e[c] as u32];
            match m.kind {
                ElemKind::Q4 => {
                    tris.push(t(0, 1, 2));
                    tris.push(t(0, 2, 3));
                }
                ElemKind::Q8 => {
                    tris.extend([t(0, 4, 7), t(4, 1, 5), t(5, 2, 6), t(6, 3, 7), t(4, 5, 6), t(4, 6, 7)]);
                }
            }
        }
        // drop degenerate triangles of collapsed elements
        tris.retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
        let lines = m
            .boundary_edges()
            .iter()
            .map(|ed| {
                let a = ed.nodes[0];
                let b = ed.nodes[1];
                [verts[a], verts[b]]
            })
            .collect();
        FieldMesh { verts, tris, lines, points: vec![] }
    }
}

/// Displacement and stress node fields of a plane solution: u_x, u_y, |u|, σ_xx, σ_yy, τ_xy, von Mises
/// (plane strain: with σ_zz = ν (σ_xx + σ_yy)).
pub(crate) fn plane_fields(solid: &Solid2d, u: &[f64], kind: PlaneKind, nu: f64) -> Vec<NodeField> {
    plane_fields_thermal(solid, u, kind, nu, [0.0; 3], 0.0)
}

/// Displacement and thermoelastic stress node fields with uniform initial thermal strain `eps_th`
/// and plane-strain out-of-plane thermal stress offset `sz_th = −E α ΔT` (0 for plane stress).
pub(crate) fn plane_fields_thermal(
    solid: &Solid2d,
    u: &[f64],
    kind: PlaneKind,
    nu: f64,
    eps_th: [f64; 3],
    sz_th: f64,
) -> Vec<NodeField> {
    let n = solid.mesh.n_nodes();
    let st = solid.nodal_stress_thermal(u, eps_th);
    let ux: Vec<f64> = (0..n).map(|i| u[2 * i]).collect();
    let uy: Vec<f64> = (0..n).map(|i| u[2 * i + 1]).collect();
    let um: Vec<f64> = ux.iter().zip(&uy).map(|(a, b)| a.hypot(*b)).collect();
    let vm: Vec<f64> = st.iter().map(|s| von_mises_with_sz_offset(s, kind, nu, sz_th)).collect();
    vec![
        nf("displacement |u|", "m", um),
        nf("displacement u_x", "m", ux),
        nf("displacement u_y", "m", uy),
        nf("stress σ_xx", "Pa", st.iter().map(|s| s[0]).collect()),
        nf("stress σ_yy", "Pa", st.iter().map(|s| s[1]).collect()),
        nf("stress τ_xy", "Pa", st.iter().map(|s| s[2]).collect()),
        nf("von Mises stress", "Pa", vm),
    ]
}

fn von_mises_with_sz_offset(s: &[f64; 3], kind: PlaneKind, nu: f64, sz_offset: f64) -> f64 {
    let sz = if kind == PlaneKind::Strain { nu * (s[0] + s[1]) + sz_offset } else { 0.0 };
    (0.5 * ((s[0] - s[1]).powi(2) + (s[1] - sz).powi(2) + (sz - s[0]).powi(2)) + 3.0 * s[2] * s[2]).max(0.0).sqrt()
}

/// Thermal expansion coefficient α [1/K] from a connected `fe_solid` / `fe_shell` part's
/// `alpha` property when wired (respecting `Value::Param`), otherwise `alpha_val`.
pub(crate) fn iso_alpha(p: &P, alpha_key: &str, alpha_val: f64) -> f64 {
    let mut alpha = alpha_val;
    if let Some(part) =
        analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell"]).into_iter().next()
        && !analysis_map::is_param_driven(p.comp, alpha_key)
        && let Some(ap) = analysis_map::eval_part_material(p.project, p.case, part, "alpha")
    {
        alpha = ap;
    }
    alpha
}

/// Isotropic plane material from a connected `fe_solid` / `fe_shell` part when wired (respecting
/// `Value::Param`), otherwise from `e_val`, `nu_val`. For two-body contact keys (`e2`, `nu2`),
/// only a second wired part supplies body 2's properties so body 1 never overwrites body 2 when a
/// single part is wired.
pub(crate) fn iso(
    p: &P,
    e_key: &str,
    nu_key: &str,
    e_val: f64,
    nu_val: f64,
    pk: PlaneKind,
) -> Result<(D2, f64, f64), String> {
    let mut e = check_pos(&p.comp.name, e_key, e_val)?;
    let mut nu = nu_val;
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell"]);
    let part_idx = usize::from(e_key.ends_with('2') || nu_key.ends_with('2'));
    if let Some(part) = parts.get(part_idx).copied() {
        if !analysis_map::is_param_driven(p.comp, e_key)
            && let Some(ep) = analysis_map::eval_part_material(p.project, p.case, part, "E")
            && ep > 0.0
        {
            e = ep;
        }
        if !analysis_map::is_param_driven(p.comp, nu_key)
            && let Some(np) = analysis_map::eval_part_material(p.project, p.case, part, "nu")
            && np > -1.0
            && np < 0.5
        {
            nu = np;
        }
    }
    if !(nu > -1.0 && nu < 0.5) {
        return Err(format!("{}: '{nu_key}' must lie in (−1, 0.5)", p.comp.name));
    }
    Ok((super::mat::iso_plane(e, nu, pk), e, nu))
}
