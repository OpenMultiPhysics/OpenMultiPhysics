//! The bearing components of the model library: `bearing_rolling` and `bearing_journal`.
//!
//! Both connect two 3D mechanical parts: 'A' carries the shaft (inner ring, journal), 'B' the
//! housing (outer ring, bushing); an open interface is the ground. The bearing frame sits at the
//! location of the component with its z axis along 'axis'; the result channels are in that frame.

use super::journal::{Film, JournalBearing};
use super::law::BodyLaw;
use super::rolling::{RollingBearing, e_eff};
use crate::comp_def::{Cat, CompDef, Dim, Domain, ParamDef, Side, interface, location_params};
use crate::issue::Issue;
use crate::model::Project;
use crate::params::P;
use std::sync::{Arc, atomic::AtomicU64};

/// Component kinds of this module.
pub const KINDS: &[&str] = &["bearing_rolling", "bearing_journal"];

/// Whether `kind` is a bearing component.
pub fn is_bearing(kind: &str) -> bool {
    KINDS.contains(&kind)
}

/// Rolling bearing types.
pub const ROLLING_TYPES: &[&str] =
    &["Deep groove ball", "Angular contact ball", "Cylindrical roller", "Tapered roller"];
const BALL: &[&str] = &["Deep groove ball", "Angular contact ball"];
const ROLLER: &[&str] = &["Cylindrical roller", "Tapered roller"];
const ANGLED: &[&str] = &["Angular contact ball", "Tapered roller"];

/// Journal film models.
pub const FILM_MODELS: &[&str] = &["Short bearing (Ocvirk, π-film)", "Finite length (Reynolds, finite differences)"];
const FINITE: &[&str] = &["Finite length (Reynolds, finite differences)"];

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `bearing_rolling` (excluding shared placement params).
    pub struct BearingRollingParams {
        bearing_type("type"): choice("Bearing type", "Main", ROLLING_TYPES, "Deep groove ball")
            .help("Deep groove ball bearings carry axial load in both directions (contact on either groove shoulder), angular contact ball and tapered roller bearings in the +axis direction only (load on the shaft toward +z pushes it off), cylindrical roller bearings radial load only."),
        z: int("Number of rolling elements", "Main", 9),
        d: num("Ball / roller diameter", "Main", "m", 0.0127),
        dm: num("Pitch diameter", "Main", "m", 0.065)
            .help("Bearing pitch diameter d_m [m] (diameter of the circle through the rolling-element centers; must exceed ball/roller diameter D)."),
        alpha0: num("Nominal contact angle", "Main", "deg", 25.0)
            .when("type", ANGLED)
            .help("Nominal unloaded contact angle α₀ [deg] in (0°, 90°) between the contact normal and the radial plane (sets axial vs. radial load capacity)."),
        clearance: num("Diametral clearance", "Main", "m", 0.0)
            .help("Radial internal clearance P_d (diametral); the radial play is P_d/2. Negative values are treated as zero (use the axial displacement of an angular contact pair for preload)."),
        fi: num("Inner groove conformity r_i/D", "Geometry", "-", 0.52)
            .when("type", BALL)
            .help("Inner-raceway groove conformity ratio f_i = r_i / D [-] (> 0.5; typical 0.515–0.53 for ball bearings, controlling osculation and Hertz stress)."),
        fo: num("Outer groove conformity r_o/D", "Geometry", "-", 0.53)
            .when("type", BALL)
            .help("Outer-raceway groove conformity ratio f_o = r_o / D [-] (> 0.5; typical 0.52–0.54 for ball bearings)."),
        length: num("Effective roller length", "Geometry", "m", 0.012)
            .when("type", ROLLER),
        e_mod("E"): num("Young's modulus (rings and elements)", "Contact", "Pa", 2.08e11),
        nu: num("Poisson's ratio", "Contact", "-", 0.3),
        k_contact: num("Contact stiffness override", "Contact", "N/m^n", 0.0)
            .help("K of Q = K δ^n per rolling element (inner and outer contact in series; n = 1.5 for balls, 10/9 for rollers). 0: from Hertz theory (balls) or Palmgren's line-contact formula (rollers)."),
        c_contact: num("Contact damping per element", "Contact", "N·s/m", 100.0)
            .help("Viscous damping along the contact normal of every loaded element (lubricant film and ring hysteresis)."),
        cage: boolean("Elements move with the cage", "Contact", true)
            .help("The elements orbit at the cage speed (1 - D cos α / d_m)/2 of the shaft speed, so the stiffness varies at the ball-pass frequency (varying compliance). Off: elements at fixed angles."),
        eta0: num("Lubricant viscosity (film output)", "Lubrication", "Pa·s", 0.0)
            .help("Viscosity at ambient pressure for the Hamrock–Dowson (balls) / Pan–Hamrock (rollers) minimum film thickness of the most loaded inner-race contact. 0: no film output."),
        alpha_pv: num("Pressure-viscosity coefficient", "Lubrication", "1/Pa", 2e-8)
            .help("Barus pressure-viscosity coefficient α [1/Pa] of the lubricant used in the Hamrock–Dowson / Pan–Hamrock EHL film thickness calculation (typical 1.5e-8–2.5e-8 1/Pa for mineral oils)."),
        mu_friction: num("Rolling friction coefficient μ_f", "Thermal", "-", 0.0)
            .help("Effective load-dependent rolling friction coefficient μ_f [-] (0: frictionless spin; typical 0.001–0.0025 for ball/roller bearings). When > 0, applies resistive spin torque T_f = μ_f·(F_r + F_a)·d_m/2 + M_0(η, n) and exports friction power loss to a wired heat interface."),
        visc_beta: num("Viscosity temperature exponent β", "Thermal", "K", 0.0)
            .help("Arrhenius oil viscosity-temperature exponent β [K] in η(T) = η₀·exp(β·(1/T − 1/T_ref)) when the heat interface is wired (0: constant viscosity; typical 2500–4500 K for mineral oils)."),
        visc_t_ref: num("Viscosity reference temperature", "Thermal", "K", 313.15)
            .help("Reference temperature T_ref [K] at which eta0 applies (default 313.15 K = 40 °C)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `bearing_journal` (excluding shared placement params).
    pub struct BearingJournalParams {
        d: num("Journal diameter", "Main", "m", 0.05),
        l: num("Bearing length", "Main", "m", 0.025)
            .help("Axial length L [m] of the cylindrical bearing film (> 0; short-bearing theory is valid for L/D ≲ 0.5, choose Finite length for larger L/D)."),
        clearance: num("Radial clearance", "Main", "m", 50e-6),
        mu: num("Lubricant dynamic viscosity", "Main", "Pa·s", 0.02)
            .help("Dynamic viscosity μ [Pa·s] (> 0) of the incompressible lubricant film at visc_t_ref."),
        film: choice("Film model", "Main", FILM_MODELS, FILM_MODELS[0])
            .help("Short bearing: Ocvirk's closed-form pressure (L/D ≤ 0.5), Gümbel π-film cavitation, fast. Finite length: Reynolds equation on a grid with the Reynolds cavitation condition (any L/D, slower)."),
        n_theta: int("Grid points around", "Main", 72)
            .when("film", FINITE)
            .help("Number of circumferential finite-difference grid points around the 360° film for the Finite length Reynolds solver (minimum 8)."),
        n_z: int("Grid intervals along", "Main", 16)
            .when("film", FINITE)
            .help("Number of axial finite-difference grid intervals across the full bearing length L for the Finite length Reynolds solver (minimum 2; solved on half-length by midplane symmetry)."),
        k_contact: num("Contact stiffness beyond the clearance", "Support", "N/m", 1e9)
            .help("Radial metal-to-metal penalty contact stiffness [N/m] engaged when journal eccentricity exceeds the radial clearance c."),
        k_axial: num("Axial stiffness", "Support", "N/m", 0.0)
            .help("The film carries radial loads only. A thrust collar or other axial support of the shaft can be given as a linear axial spring here (0: free)."),
        k_tilt: num("Tilt stiffness", "Support", "N·m/rad", 0.0)
            .help("Moment support against tilting (0: free; a shaft in two journal bearings needs none)."),
        friction: boolean("Viscous friction torque", "Support", true),
        visc_beta: num("Viscosity temperature exponent β", "Thermal", "K", 0.0)
            .help("Arrhenius oil viscosity-temperature exponent β [K] in μ(T) = μ₀·exp(β·(1/T − 1/T_ref)) when the heat interface is wired (0: constant viscosity; typical 2500–4500 K for mineral oils)."),
        visc_t_ref: num("Viscosity reference temperature", "Thermal", "K", 313.15)
            .help("Reference temperature T_ref [K] at which mu applies (default 313.15 K = 40 °C)."),
    }
}

fn rolling_params() -> Vec<ParamDef> {
    let mut p = location_params(true, [0.0, 0.0, 1.0]);
    p.extend(BearingRollingParams::param_defs());
    p
}

fn journal_params() -> Vec<ParamDef> {
    let mut p = location_params(true, [0.0, 0.0, 1.0]);
    p.extend(BearingJournalParams::param_defs());
    p
}

/// Per-attribute help overrides for the bearing domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `bearing_rolling` and `bearing_journal`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    match kind {
        "bearing_rolling" | "bearing_journal" => Some(
            "Bearing between a shaft (A, inner ring) and a housing (B, outer ring), applied as a force law in the load frame (z along the bearing axis). It contributes stiffness and damping matrices (numerical Jacobian), so it needs a direct solver or ADMM (not BB / APGD / PSOR; see [[manual:Studies and solvers]]). The rolling bearing reports the radial and axial load and the speed, the inputs of the ISO 281 Bearing Life monitor.",
        ),
        _ => None,
    }
}

/// Library entries of the bearing components.
pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: "bearing_rolling",
            name: "Rolling Bearing (ball / roller)",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "◎",
            chrono: "ChLoadBodyBody (force law in Rust)",
            description: "Rolling-element bearing between a shaft (A, inner ring) and a housing (B, outer ring): Hertzian ball (Q = K δ^1.5) or roller (Q = K δ^10/9) contacts summed over the rolling elements, with radial clearance, contact angle, load zone and the elements orbiting with the cage; 5 degrees of freedom (radial, axial, tilt), free rotation about the axis. Outputs the radial and axial load and the speed for the ISO 281 Bearing Life monitor, the most loaded element, the Hertz pressure and the EHL film thickness.",
            interfaces: vec![
                interface("A", Domain::Mech, false, Side::Left),
                interface("B", Domain::Mech, false, Side::Right),
                interface("heat", Domain::Heat, false, Side::Bottom),
            ],
            params: rolling_params(),
        },
        CompDef {
            kind: "bearing_journal",
            name: "Journal Bearing (hydrodynamic)",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "◯",
            chrono: "ChLoadBodyBody (force law in Rust)",
            description: "Plain hydrodynamic journal bearing between a journal (A) and its bushing (B): oil-film force of the Reynolds equation for the moving journal (Ocvirk short bearing with π-film, or a finite-length finite-difference solution), so that the film stiffness and damping, the attitude angle and oil whirl follow from the motion. Wire the optional 'heat' interface to export viscous friction power loss and feed oil temperature back into viscosity μ(T). Outputs eccentricity ratio, attitude angle, minimum film thickness, Sommerfeld number, friction torque and power loss. Radial loads only: add the axial / tilt support stiffness or other supports.",
            interfaces: vec![
                interface("A", Domain::Mech, false, Side::Left),
                interface("B", Domain::Mech, false, Side::Right),
                interface("heat", Domain::Heat, false, Side::Bottom),
            ],
            params: journal_params(),
        },
    ]
}

/// The force law of a bearing component from its attributes.
pub fn law_from_params(kind: &str, p: &P) -> Result<Box<dyn BodyLaw>, String> {
    law_from_params_with_temp(kind, p, None)
}

/// The force law of a bearing component with an optional shared live temperature atomic [K]
/// driven by a coupled thermal network on the bearing's `heat` interface.
pub fn law_from_params_with_temp(
    kind: &str,
    p: &P,
    temp_k: Option<Arc<AtomicU64>>,
) -> Result<Box<dyn BodyLaw>, String> {
    law_from_params_with_couplings(kind, p, temp_k, None)
}

/// The force law of a bearing component with optional shared live temperature [K] and radial
/// wear-clearance increment [m] atomics driven by coupled thermal and life/wear monitors.
pub fn law_from_params_with_couplings(
    kind: &str,
    p: &P,
    temp_k: Option<Arc<AtomicU64>>,
    wear_clearance: Option<Arc<AtomicU64>>,
) -> Result<Box<dyn BodyLaw>, String> {
    let name = &p.comp.name;
    match kind {
        "bearing_rolling" => {
            let rp = BearingRollingParams::try_read(p)?;
            let ep = e_eff(rp.e_mod, rp.nu, rp.e_mod, rp.nu);
            let z = rp.z.max(0) as usize;
            let angled = ANGLED.contains(&rp.bearing_type.as_str());
            let alpha0 = if angled { rp.alpha0.to_radians() } else { 0.0 };
            let mut b = if BALL.contains(&rp.bearing_type.as_str()) {
                RollingBearing::ball(z, rp.d, rp.dm, alpha0, rp.clearance, rp.fi, rp.fo, ep, !angled)
            } else {
                RollingBearing::roller(z, rp.d, rp.dm, rp.length, alpha0, rp.clearance, ep)
            };
            if rp.k_contact > 0.0 {
                b.k = rp.k_contact;
            }
            if !(b.k > 0.0 && b.k.is_finite()) {
                return Err(format!(
                    "{name}: the contact stiffness could not be computed (check the diameters and conformities)"
                ));
            }
            b.c_contact = rp.c_contact.max(0.0);
            b.cage = rp.cage;
            b.eta0 = rp.eta0.max(0.0);
            b.alpha_pv = rp.alpha_pv.max(0.0);
            b.mu_friction = rp.mu_friction.max(0.0);
            b.visc_beta = rp.visc_beta;
            b.t_ref = rp.visc_t_ref.max(1.0);
            b.temp_k = temp_k;
            b.wear_clearance = wear_clearance;
            Ok(Box::new(b))
        }
        "bearing_journal" => {
            let jp = BearingJournalParams::try_read(p)?;
            let film = if FINITE.contains(&jp.film.as_str()) {
                Film::Finite { n_theta: jp.n_theta.max(8) as usize, n_z: jp.n_z.max(2) as usize }
            } else {
                Film::Short
            };
            let mut b = JournalBearing::new(0.5 * jp.d, jp.l, jp.clearance, jp.mu, film);
            b.k_contact = jp.k_contact.max(0.0);
            b.k_axial = jp.k_axial.max(0.0);
            b.k_tilt = jp.k_tilt.max(0.0);
            b.friction = jp.friction;
            b.visc_beta = jp.visc_beta;
            b.t_ref = jp.visc_t_ref.max(1.0);
            b.temp_k = temp_k;
            b.wear_clearance = wear_clearance;
            Ok(Box::new(b))
        }
        _ => Err(format!("{name}: '{kind}' is not a bearing")),
    }
}

/// Model checks of the bearing components.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| is_bearing(&c.kind)) {
        let pp = P { comp: c, project: p, case: 0 };
        let err =
            |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        let warn =
            |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
        // attributes bound to case parameters are checked when the run builds the law
        let num = |k: &str| -> Option<f64> { pp.num(k).ok() };
        if c.kind == "bearing_rolling" {
            let ty = pp.choice("type");
            if let (Some(d), Some(dm)) = (num("d"), num("dm")) {
                if !(d > 0.0) {
                    err(out, "the ball / roller diameter must be > 0".into());
                } else if !(dm > d) {
                    err(out, "the pitch diameter must exceed the ball / roller diameter".into());
                }
            }
            if pp.int("z").map(|z| z < 3).unwrap_or(false) {
                err(out, "a rolling bearing needs at least 3 rolling elements".into());
            }
            if BALL.contains(&ty.as_str()) {
                for k in ["fi", "fo"] {
                    if num(k).map(|f| !(f > 0.5)).unwrap_or(false) {
                        err(
                            out,
                            format!(
                                "groove conformity '{k}' must be > 0.5 (groove radius larger than the ball radius)"
                            ),
                        );
                    }
                }
            } else if num("length").map(|l| !(l > 0.0)).unwrap_or(false) {
                err(out, "the effective roller length must be > 0".into());
            }
            if ANGLED.contains(&ty.as_str()) && num("alpha0").map(|a| !(a > 0.0 && a < 90.0)).unwrap_or(false) {
                err(
                    out,
                    "the contact angle of an angular contact / tapered bearing must be between 0 and 90 deg".into(),
                );
            }
            if num("clearance").map(|v| v < 0.0).unwrap_or(false) {
                warn(out, "negative clearance (preload) is treated as zero: preload an angular contact pair by its axial position instead".into());
            }
        } else {
            for (k, what) in [
                ("d", "journal diameter"),
                ("l", "bearing length"),
                ("clearance", "radial clearance"),
                ("mu", "viscosity"),
            ] {
                if num(k).map(|v| !(v > 0.0)).unwrap_or(false) {
                    err(out, format!("the {what} must be > 0"));
                }
            }
            if let (Some(d), Some(l)) = (num("d"), num("l")) {
                if d > 0.0 && l / d > 0.5 && !FINITE.contains(&pp.choice("film").as_str()) {
                    warn(
                        out,
                        format!(
                            "L/D = {:.2}: the short-bearing theory overestimates the load capacity for L/D > 0.5 (by 17 % at L/D = 0.5, ε = 0.5); choose the finite-length film model",
                            l / d
                        ),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defs_are_consistent() {
        let d = defs();
        assert_eq!(d.len(), KINDS.len());
        for (def, kind) in d.iter().zip(KINDS) {
            assert_eq!(def.kind, *kind);
            assert!(def.interfaces.iter().any(|i| i.name == "A") && def.interfaces.iter().any(|i| i.name == "B"));
            for key in ["loc_mode", "pos", "axis"] {
                assert!(def.params.iter().any(|p| p.key == key), "{kind}: {key}");
            }
        }
        assert!(
            super::super::rolling::CHANNELS.iter().any(|c| c.0 == "radial force Fr")
                && super::super::rolling::CHANNELS.iter().any(|c| c.0 == "speed (rpm)")
        );
    }
}
