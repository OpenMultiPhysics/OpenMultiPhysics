//! Model-map components for liquid-metal MHD blanket ducts and general-purpose academic
//! 6-group point kinetics + passive natural-circulation thermosyphon thermal-hydraulics:
//!
//! | Kind | Physics core | Outputs |
//! |---|---|---|
//! | `mhd_blanket_duct` | Liquid-metal PbLi / NaK-78 / FLiBe MHD duct CHT ([`super::hartmann`]) | `Hartmann number`, `pressure drop (Pa)`, axial `T_bulk(x)` & `T_wall(x)`, 1D/2D velocity |
//! | `th_point_kinetics` | 6-group delayed-neutron point kinetics + thermosyphon ([`super::point_kinetics`]) | `normalized power`, `coolant T (K)`, `natural circulation flow (kg/s)`, reactivity |
//!
//! # Governing equations (SI units)
//!
//! * **Liquid-Metal MHD Blanket Duct (`mhd_blanket_duct`)** — Hartmann (1937); Shercliff (1953);
//!   Hunt (1965); Jauch et al. (1986); Serrano-López et al. (2013):
//!   Hartmann number $Ha = B a \sqrt{\sigma/\mu}$, Stuart number $N = Ha^2/Re$, magnetic Reynolds
//!   number $Re_m = \mu_0 \sigma \bar{u} a$. Axial pressure drop integrates the exact Hunt (1965)
//!   series (reducing to Shercliff 1953 for insulating walls $c_H = 0$). Axial energy balance
//!   $\dot{m} c_p dT_b/dx = q''_w P_w + q''' A$ with liquid-metal MHD Nusselt correlation bridging
//!   Poiseuille ($Nu = 8.235$) to Hartmann plug flow ($Nu = 12$) and Lyon turbulent Peclet enhancement.
//!
//! * **Academic Point Kinetics & Passive Thermosyphon (`th_point_kinetics`)** — Strictly general-purpose
//!   textbook physics (EAR §734.7 public-domain safe harbor): Duderstadt & Hamilton (1976);
//!   Keepin et al. (1957) U-235 6-group delayed neutrons; Way & Wigner (1948) decay heat;
//!   Todreas & Kazimi (2011) Boussinesq natural-circulation thermosyphon:
//!   $$\frac{dn}{dt} = \frac{\rho(t) - \beta}{\Lambda} n + \sum_{i=1}^6 \lambda_i C_i, \qquad
//!     \frac{dC_i}{dt} = \frac{\beta_i}{\Lambda} n - \lambda_i C_i,$$
//!   with linear Doppler & coolant reactivity feedback $\rho = \rho_{\text{ext}} + \alpha_f(T_f - T_{f,0}) + \alpha_c(T_c - T_{c,0})$
//!   integrated by L-stable 2-stage Rosenbrock ROS2, coupled to the passive buoyancy thermosyphon
//!   $(L/A) d\dot{m}/dt = g \rho_0 \beta_{\text{th}} (T_{\text{hot}} - T_{\text{cold}})\Delta z - \frac{K}{2\rho_0 A^2}\dot{m}|\dot{m}|$,
//!   whose steady-state analytical flow rate is $\dot{m}_{\text{ss}} = (2 g \rho_0^2 \beta_{\text{th}} Q \Delta z A^2 / (c_p K))^{1/3}$.

use super::hartmann::{
    MhdBlanketDuct, MhdDuctSolver2d, MhdFluid, hartmann_channel_exact, hartmann_number, magnetic_reynolds,
};
use super::point_kinetics::{
    DecayHeatCurve, KEEPIN_U235_6GROUP, PointKineticsParams, PointKineticsSolver, ThermosyphonConfig, ThermosyphonLoop,
    inhour_omega, prompt_jump_ratio,
};
use crate::comp_def::{Cat, CompDef, Dim, Domain, Physics, Side, interface};
use crate::exec::STOPPED;
use crate::issue::Issue;
use crate::model::{Component, Project, Value};
use crate::params::P;
use crate::result::{ChannelMeta, Curve, CurveDomain};
use crate::run::CaseResult;
use crate::validate::analysis_map;
use std::sync::atomic::{AtomicBool, Ordering};

pub const MHD_BLANKET_DUCT: &str = "mhd_blanket_duct";
pub const TH_POINT_KINETICS: &str = "th_point_kinetics";

/// All MHD and academic point-kinetics / thermosyphon component kinds.
pub const KINDS: &[&str] = &[MHD_BLANKET_DUCT, TH_POINT_KINETICS];

pub const MHD_FLUIDS: &[&str] = &["Pb-17Li", "NaK-78", "FLiBe"];
pub const PK_MODES: &[&str] = &["Reactivity step (ROS2 + feedback)", "Decay-heat thermosyphon (shutdown)"];

pub fn is_mhd(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_mhd(p: &Project) -> bool {
    p.components.iter().any(|c| is_mhd(&c.kind))
}

/// Whether the model is driven exclusively by `mhd_blanket_duct` / `th_point_kinetics` components
/// (standalone or wired to physical ducts, thermal BCs, magnetic sources, and fluid/hydraulic loops).
pub fn mhd_only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, is_mhd)
}

/// Physics filter classification for library panels.
pub fn physics(kind: &str) -> Vec<Physics> {
    match kind {
        MHD_BLANKET_DUCT => vec![Physics::Fluids, Physics::Magnetic, Physics::Thermal],
        TH_POINT_KINETICS => vec![Physics::Fluids, Physics::Thermal],
        _ => vec![Physics::Thermal],
    }
}

/// Model-reference notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        MHD_BLANKET_DUCT => {
            "Liquid-metal and molten-salt magnetohydrodynamic (MHD) rectangular blanket duct conjugate heat transfer study.\n\n\
- Fluids: open-literature thermophysical and electrical conductivity correlations for Pb-17Li (Jauch et al. 1986), NaK-78, and FLiBe (Serrano-López et al. 2013).\n\
- Pressure drop: exact Hunt (1965) analytical series for conducting Hartmann walls (conductance ratio c_H), reducing to Shercliff (1953) for electrically insulating walls (c_H = 0).\n\
- Heat transfer: axial enthalpy balance with MHD Nusselt correlation bridging Poiseuille (Nu = 8.235) to Hartmann plug flow (Nu = 12) and magnetic turbulence suppression.\n\
- Optional 2D cross-section: coupled sparse FVM solver for (u, b_x) capturing Hunt side-wall jets.\n\
- Runs on its own (standalone study component)."
        }
        TH_POINT_KINETICS => {
            "General-purpose academic 6-group delayed-neutron point kinetics coupled with a passive single-phase natural-circulation thermosyphon loop.\n\n\
- Point kinetics: Keepin (1957) 6-group U-235 delayed-neutron data solved by L-stable 2-stage Rosenbrock ROS2 (Duderstadt & Hamilton 1976) with Doppler fuel and coolant temperature reactivity feedback.\n\
- Passive decay-heat thermosyphon: open Way–Wigner (1948) empirical decay-heat curve driving Boussinesq buoyancy circulation against quadratic loop friction (Todreas & Kazimi 2011).\n\
- Outputs: time histories for normalized power, coolant temperature (K), fuel temperature (K), natural circulation flow (kg/s), plus prompt-jump, Inhour, and steady-state thermosyphon flow references.\n\
- Runs on its own (standalone study component)."
        }
        _ => "",
    }
}

/// Per-attribute help overrides for MHD kinds (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for MHD kinds.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    let n = notes(kind);
    (!n.is_empty()).then_some(n)
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mhd_blanket_duct`.
    pub struct MhdBlanketDuctParams {
        fluid: choice("Working fluid", "Fluid & Field", MHD_FLUIDS, MHD_FLUIDS[0])
            .help("Electrically conducting coolant preset supplying temperature-dependent density, viscosity, specific heat, thermal conductivity, and electrical conductivity (Pb-17Li, NaK-78, or FLiBe)."),
        b_field: num("Transverse magnetic field B", "Fluid & Field", "T", 4.0)
            .help("Uniform transverse magnetic flux density B [T] perpendicular to the flow direction; sets the Hartmann number Ha = B * a * sqrt(sigma / mu) and MHD pressure drop."),
        length: num("Duct axial length L", "Duct Geometry", "m", 2.0)
            .help("Axial length L of the rectangular MHD coolant duct [m]."),
        half_height_a: num("Half-height a (along B)", "Duct Geometry", "m", 0.05)
            .help("Duct half-height a [m] measured parallel to the applied magnetic field B (characteristic Hartmann length scale; total height is 2a)."),
        half_width_b: num("Half-width b (perp. to B)", "Duct Geometry", "m", 0.05)
            .help("Duct half-width b [m] measured perpendicular to both the flow and magnetic field B (cross-sectional area is 4ab)."),
        wall_conductance: num("Hartmann wall conductance ratio c_H", "Duct Geometry", "-", 0.0)
            .help("c_H = 0: electrically insulating Shercliff duct; c_H > 0: conducting Hunt Hartmann walls."),
        mass_flow: num("Coolant mass flow rate", "Thermal-Hydraulics", "kg/s", 20.0)
            .help("Coolant mass flow rate through the duct [kg/s], determining mean velocity, axial bulk temperature rise, and pumping power."),
        t_inlet: num("Coolant inlet temperature", "Thermal-Hydraulics", "K", 600.0)
            .help("Bulk coolant temperature entering the duct at x = 0 [K]."),
        wall_heat_flux: num("Uniform wall heat flux q''", "Thermal-Hydraulics", "W/m²", 2.5e5)
            .help("Uniform surface heat flux q'' [W/m²] applied over the wetted duct perimeter into the coolant."),
        vol_heat: num("Volumetric internal heating q'''", "Thermal-Hydraulics", "W/m³", 0.0)
            .help("Uniform internal volumetric heat generation q''' [W/m³] deposited directly in the fluid volume."),
        n_axial: int("Axial discretization cells", "Discretization", 40)
            .help("Number of 1D axial control volumes along the duct length (minimum 4, clamped to 4..400) for integrating pressure drop and temperature profiles."),
        solve_2d_profile: boolean("Solve 2D (u, b_x) cross-section", "Discretization", true)
            .help("Solves the coupled 2D quarter-duct FVM momentum-induction equations (16x16) for peak-to-mean jet velocity and stores the 2D velocity field."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `th_point_kinetics`.
    pub struct ThPointKineticsParams {
        mode: choice("Transient scenario", "Scenario", PK_MODES, PK_MODES[0])
            .help("Simulation scenario: delayed-neutron reactivity step with temperature feedback (ROS2) or post-shutdown Way-Wigner decay-heat natural circulation."),
        p0: num("Nominal thermal power P0", "Kinetics", "W", 1.0e6)
            .help("Initial steady-state or pre-shutdown reference thermal power P0 [W] scaling heat input to the thermosyphon loop."),
        rho_step_dollars: num("Step reactivity insertion", "Kinetics", "$", 0.25)
            .when("mode", &PK_MODES[..1])
            .help("External step reactivity in dollars (1$ = β_total ≈ 0.006495). Stay below 1$ for delayed-supercritical transients."),
        alpha_fuel: num("Doppler fuel feedback α_f", "Kinetics", "1/K", -2.5e-5)
            .when("mode", &PK_MODES[..1])
            .help("Linear fuel temperature reactivity feedback coefficient alpha_f [1/K] (negative values provide prompt self-stabilizing Doppler feedback)."),
        alpha_coolant: num("Coolant temperature feedback α_c", "Kinetics", "1/K", -1.5e-4)
            .when("mode", &PK_MODES[..1])
            .help("Linear coolant temperature reactivity feedback coefficient alpha_c [1/K] (negative values stabilize power as coolant warms)."),
        lambda_gen: num("Prompt neutron generation time Λ", "Kinetics", "s", 5.0e-5)
            .when("mode", &PK_MODES[..1])
            .help("Mean prompt neutron generation time Lambda [s] governing the prompt-jump time scale (typically 1e-5 to 1e-4 s for thermal systems)."),
        t_operation: num("Pre-shutdown operation time", "Decay Heat", "s", 86_400.0)
            .when("mode", &PK_MODES[1..2])
            .help("Operating duration prior to shutdown for the Way–Wigner (1948) empirical decay-heat law."),
        loop_height: num("Thermosyphon elevation Δz", "Thermosyphon Loop", "m", 6.0)
            .help("Vertical elevation difference Delta z [m] between the thermal centers of the heat source and heat sink driving buoyancy head."),
        loop_length: num("Circulation loop length", "Thermosyphon Loop", "m", 18.0)
            .help("Total flow path length L [m] of the single-phase natural-circulation loop, governing fluid inertia L/A."),
        flow_area: num("Reference loop flow area", "Thermosyphon Loop", "m²", 0.05)
            .help("Reference cross-sectional flow area A [m²] of the thermosyphon loop used in the buoyancy momentum and friction balance."),
        k_loss: num("Total loop loss coefficient K_tot", "Thermosyphon Loop", "-", 12.0)
            .help("Lumped dimensionless hydraulic form- and friction-loss coefficient K_tot [-] resisting circulation as K_tot * m_dot^2 / (2 * rho * A^2)."),
        hx_ua: num("Heat sink conductance UA", "Thermosyphon Loop", "W/K", 5.0e4)
            .help("Overall thermal conductance UA [W/K] of the loop heat exchanger rejecting heat to the ultimate heat sink."),
        t_sink: num("Ultimate heat sink temperature", "Thermosyphon Loop", "K", 313.15)
            .help("Fixed temperature of the ultimate heat sink [K] on the cold side of the heat exchanger."),
        duration: num("Transient duration", "Time Integration", "s", 60.0)
            .help("Total simulated transient duration [s]."),
        dt: num("Time step", "Time Integration", "s", 0.1)
            .help("Fixed time step dt [s] for the L-stable ROS2 kinetics and thermosyphon integrator (must not exceed duration)."),
    }
}

/// Library definitions for `mhd_blanket_duct` and `th_point_kinetics`.
pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: MHD_BLANKET_DUCT,
            name: "MHD Blanket Duct (CHT)",
            dim: Dim::D1,
            cat: Cat::Thermal,
            also: &[Dim::D2],
            icon: "MHD",
            chrono: "MHD: Hartmann / Shercliff / Hunt duct pressure drop & CHT solver",
            description: "Liquid-metal (Pb-17Li, NaK-78) or molten-salt (FLiBe) rectangular MHD blanket duct conjugate heat transfer study. Computes Hartmann, Stuart, and magnetic Reynolds numbers, Hunt/Shercliff MHD pressure drop, pumping power, axial bulk and wall temperature profiles T_bulk(x) and T_wall(x), 1D Hartmann velocity profile, and optional 2D (u, b_x) cross-section field. Wire 'duct', 'magnetic', 'thermal', and 'fluid' to the duct solid, magnetic domain/source, thermal BCs, and flow domain on the model map (also runs standalone).",
            interfaces: vec![
                interface("duct", Domain::Mech, false, Side::Left),
                interface("magnetic", Domain::Magnetic, false, Side::Top),
                interface("thermal", Domain::Heat, false, Side::Bottom),
                interface("fluid", Domain::Fluid, false, Side::Right),
            ],
            params: MhdBlanketDuctParams::param_defs(),
        },
        CompDef {
            kind: TH_POINT_KINETICS,
            name: "Point Kinetics & Thermosyphon",
            dim: Dim::D0,
            cat: Cat::Thermal,
            also: &[Dim::D1],
            icon: "PK",
            chrono: "Thermal-hydraulics: 6-group ROS2 point kinetics & passive thermosyphon loop",
            description: "General-purpose textbook 6-group delayed-neutron point kinetics (Keepin U-235, L-stable ROS2) with Doppler/coolant reactivity feedback coupled to a passive single-phase natural-circulation thermosyphon loop (Way–Wigner decay heat, Todreas–Kazimi Boussinesq momentum/energy balance). Outputs normalized power, coolant temperature, and natural circulation mass flow rate. Wire 'thermal' to heat-sink/conduction/convection components, 'fluid' to a flow domain, or 'liquid' to hydraulic loop pipes/tanks on the model map (also runs standalone).",
            interfaces: vec![
                interface("thermal", Domain::Heat, false, Side::Left),
                interface("fluid", Domain::Fluid, false, Side::Bottom),
                interface("liquid", Domain::Liquid, false, Side::Right),
            ],
            params: ThPointKineticsParams::param_defs(),
        },
    ]
}

// ------------------------------------------------------------------------------------ param helpers

fn local_default(kind: &str, key: &str) -> Option<Value> {
    defs().into_iter().find(|d| d.kind == kind).and_then(|d| d.param(key).map(|p| p.default.clone()))
}

fn p_num(p: &P<'_>, key: &str) -> Result<f64, String> {
    if p.comp.params.contains_key(key) {
        return p.num(key);
    }
    match local_default(&p.comp.kind, key) {
        Some(Value::Num(v)) => Ok(v),
        Some(Value::Int(i)) => Ok(i as f64),
        _ => p.num(key),
    }
}

fn p_int(p: &P<'_>, key: &str) -> Result<i32, String> {
    Ok(p_num(p, key)?.round() as i32)
}

// ------------------------------------------------------------------------------------ validation

fn warn_unaccepted_imports(project: &Project, comp_id: u32, iface: &str, accepted: &[&str], out: &mut Vec<Issue>) {
    let mut seen = std::collections::HashSet::new();
    for other in analysis_map::connected_subgraph(project, comp_id, iface) {
        if !accepted.contains(&other.kind.as_str()) && seen.insert(other.id) {
            out.push(Issue {
                error: false,
                comp: Some(comp_id),
                conn: None,
                msg: format!(
                    "interface '{iface}' does not import '{}' ({}): accepted kinds are {}",
                    other.kind,
                    other.name,
                    accepted.join(", ")
                ),
            });
        }
    }
}

fn warn_component_imports(project: &Project, c: &Component, out: &mut Vec<Issue>) {
    match c.kind.as_str() {
        MHD_BLANKET_DUCT => {
            warn_unaccepted_imports(
                project,
                c.id,
                "thermal",
                &[
                    "heat_flux_bc",
                    "heat_source",
                    "temperature_bc",
                    "convection_bc",
                    "th_temperature",
                    "th_heat_source",
                    "th_convection",
                ],
                out,
            );
            warn_unaccepted_imports(
                project,
                c.id,
                "magnetic",
                &["mag_magnet", "mag_domain_2d", "mag_domain_3d", "mag_domain_axi"],
                out,
            );
            warn_unaccepted_imports(project, c.id, "fluid", &["cfd_domain", "cfd_inlet"], out);
            warn_unaccepted_imports(
                project,
                c.id,
                "duct",
                &[
                    "fe_solid",
                    "fe_shell",
                    "body",
                    "heat_flux_bc",
                    "heat_source",
                    "temperature_bc",
                    "convection_bc",
                    "th_temperature",
                    "th_heat_source",
                    "th_convection",
                ],
                out,
            );
        }
        TH_POINT_KINETICS => {
            warn_unaccepted_imports(
                project,
                c.id,
                "thermal",
                &[
                    "temperature_bc",
                    "th_temperature",
                    "convection_bc",
                    "th_convection",
                    "th_conduction",
                    "th_heat_source",
                ],
                out,
            );
            warn_unaccepted_imports(project, c.id, "fluid", &["cfd_domain", "cfd_inlet", "fvm_flow_2d"], out);
            warn_unaccepted_imports(project, c.id, "liquid", &["hyd_pipe", "hyd_ambient", "hyd_tank"], out);
        }
        _ => {}
    }
}

pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_mhd(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: u32, msg: String| {
        out.push(Issue { error: true, comp: Some(id), conn: None, msg });
    };
    if !mhd_only(project) {
        for c in &comps {
            out.push(Issue {
                error: false,
                comp: Some(c.id),
                conn: None,
                msg: "MHD / point-kinetics analysis component coexists with other physics and will run as a companion standalone analysis (outputs merged into the case result)".into(),
            });
            warn_component_imports(project, c, out);
        }
        return;
    }

    for c in comps {
        let p = P { comp: c, project, case: 0 };
        let check_pos = |out: &mut Vec<Issue>, key: &str| match p_num(&p, key) {
            Ok(v) if v.is_finite() && v > 0.0 => {}
            Ok(v) => err(out, c.id, format!("'{key}' must be positive (got {v})")),
            Err(e) => err(out, c.id, e),
        };
        let check_nonneg = |out: &mut Vec<Issue>, key: &str| match p_num(&p, key) {
            Ok(v) if v.is_finite() && v >= 0.0 => {}
            Ok(v) => err(out, c.id, format!("'{key}' must not be negative (got {v})")),
            Err(e) => err(out, c.id, e),
        };

        match c.kind.as_str() {
            MHD_BLANKET_DUCT => {
                warn_unaccepted_imports(
                    project,
                    c.id,
                    "thermal",
                    &[
                        "heat_flux_bc",
                        "heat_source",
                        "temperature_bc",
                        "convection_bc",
                        "th_temperature",
                        "th_heat_source",
                        "th_convection",
                    ],
                    out,
                );
                warn_unaccepted_imports(
                    project,
                    c.id,
                    "magnetic",
                    &["mag_magnet", "mag_domain_2d", "mag_domain_3d", "mag_domain_axi"],
                    out,
                );
                warn_unaccepted_imports(project, c.id, "fluid", &["cfd_domain", "cfd_inlet"], out);
                warn_unaccepted_imports(
                    project,
                    c.id,
                    "duct",
                    &[
                        "fe_solid",
                        "fe_shell",
                        "body",
                        "heat_flux_bc",
                        "heat_source",
                        "temperature_bc",
                        "convection_bc",
                        "th_temperature",
                        "th_heat_source",
                        "th_convection",
                    ],
                    out,
                );
                for k in ["length", "half_height_a", "half_width_b", "mass_flow", "t_inlet"] {
                    check_pos(out, k);
                }
                for k in ["b_field", "wall_conductance", "wall_heat_flux", "vol_heat"] {
                    check_nonneg(out, k);
                }
                if p_int(&p, "n_axial").unwrap_or(0) < 4 {
                    err(out, c.id, "'n_axial' must be at least 4".into());
                }
            }
            TH_POINT_KINETICS => {
                warn_unaccepted_imports(
                    project,
                    c.id,
                    "thermal",
                    &[
                        "temperature_bc",
                        "th_temperature",
                        "convection_bc",
                        "th_convection",
                        "th_conduction",
                        "th_heat_source",
                    ],
                    out,
                );
                warn_unaccepted_imports(project, c.id, "fluid", &["cfd_domain", "cfd_inlet", "fvm_flow_2d"], out);
                warn_unaccepted_imports(project, c.id, "liquid", &["hyd_pipe", "hyd_ambient", "hyd_tank"], out);
                for k in [
                    "p0",
                    "lambda_gen",
                    "t_operation",
                    "loop_height",
                    "loop_length",
                    "flow_area",
                    "k_loss",
                    "hx_ua",
                    "t_sink",
                    "duration",
                    "dt",
                ] {
                    check_pos(out, k);
                }
                if let (Ok(dt), Ok(dur)) = (p_num(&p, "dt"), p_num(&p, "duration"))
                    && dt > dur
                {
                    err(out, c.id, "time step 'dt' must not exceed 'duration'".into());
                }
                if let Ok(rho_d) = p_num(&p, "rho_step_dollars")
                    && (!rho_d.is_finite() || rho_d >= 0.99)
                {
                    err(
                        out,
                        c.id,
                        "'rho_step_dollars' must be finite and strictly below 0.99 $ (delayed-critical regime)".into(),
                    );
                }
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------ execution helpers

fn push_metric(res: &mut CaseResult, comp: &str, name: impl Into<String>, value: f64, unit: &str) {
    res.metrics.push((comp.to_string(), name.into(), value, unit.to_string()));
}

fn push_scalar_channel(res: &mut CaseResult, comp: &str, name: &str, unit: &str, value: f64) {
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    let n = res.time.len();
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(vec![value; n]);
}

fn push_series(res: &mut CaseResult, comp: &str, name: &str, unit: &str, t: &[f64], y: &[f64]) {
    if res.time.is_empty() {
        res.time = t.to_vec();
    }
    let n = res.time.len();
    let data = if n == t.len() {
        y.to_vec()
    } else {
        let mut v = y.to_vec();
        v.resize(n, *y.last().unwrap_or(&f64::NAN));
        v
    };
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(data);
}

fn push_curve(
    res: &mut CaseResult,
    comp: &str,
    name: impl Into<String>,
    x_name: &str,
    x_unit: &str,
    unit: &str,
    x: Vec<f64>,
    y: Vec<f64>,
) {
    if x.len() < 2 {
        return;
    }
    res.curves.push(Curve {
        comp: comp.into(),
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

// ------------------------------------------------------------------------------------ component executors

fn run_mhd_blanket_duct(p: &P<'_>, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let mp = MhdBlanketDuctParams::try_read(p)?;
    let fluid_str = mp.fluid;
    let fluid = match fluid_str.as_str() {
        "NaK-78" => MhdFluid::NaK78,
        "FLiBe" => MhdFluid::Flibe,
        _ => MhdFluid::PbLi,
    };
    let mut a = mp.half_height_a;
    let mut b = mp.half_width_b;
    let mut length = mp.length;
    let c_h = mp.wall_conductance;
    let mut b_field = mp.b_field;
    let mdot = mp.mass_flow;
    let mut t_inlet = mp.t_inlet;
    let mut q_wall = mp.wall_heat_flux;
    let mut q_vol = mp.vol_heat;
    let n_axial = mp.n_axial.clamp(4, 400) as usize;
    let solve_2d = mp.solve_2d_profile;

    // Extract duct dimensions from connected fluid domain or duct solid (respecting Value::Param).
    // Prefer a wired `cfd_domain` on `fluid` (the actual liquid-metal flow bore) over a structural
    // wall/shell on `duct` (which may include outer wall thickness or mounting flanges).
    let geom_parts = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["fluid", "duct"],
        &["cfd_domain", "fe_solid", "fe_shell", "body"],
    );
    let duct_geom =
        geom_parts.iter().copied().find(|gp| gp.kind == "cfd_domain").or_else(|| geom_parts.first().copied());
    if let Some(gp) = duct_geom
        && let Some([lx, ly, lz]) = analysis_map::part_bbox_dims(p.project, p.case, gp)
    {
        if !analysis_map::is_param_driven(p.comp, "length") && lx > 1e-4 {
            length = lx;
        }
        if !analysis_map::is_param_driven(p.comp, "half_height_a") && ly > 1e-4 {
            a = 0.5 * ly;
        }
        if !analysis_map::is_param_driven(p.comp, "half_width_b") {
            let bz = if lz > 1e-4 { 0.5 * lz } else { a };
            b = bz;
        }
    }

    // Extract thermal loads & inlet temperature from connected thermal / fluid BCs
    let th_bcs = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["duct", "thermal", "fluid"],
        &[
            "heat_flux_bc",
            "heat_source",
            "temperature_bc",
            "convection_bc",
            "th_temperature",
            "th_heat_source",
            "th_convection",
            "cfd_inlet",
        ],
    );
    let mut flux_from_bc = false;
    let mut t_from_thermal = false;
    for bc in &th_bcs {
        match bc.kind.as_str() {
            "heat_flux_bc" => {
                if !analysis_map::is_param_driven(p.comp, "wall_heat_flux")
                    && let Some(q) = analysis_map::eval_fn0(p.project, p.case, bc, "q")
                    && q >= 0.0
                {
                    q_wall = q;
                    flux_from_bc = true;
                }
            }
            "heat_source" => {
                if !analysis_map::is_param_driven(p.comp, "vol_heat")
                    && let Some(qv) = analysis_map::eval_fn0(p.project, p.case, bc, "q")
                    && qv >= 0.0
                {
                    q_vol = qv;
                }
            }
            "th_heat_source" => {
                if !flux_from_bc
                    && !analysis_map::is_param_driven(p.comp, "wall_heat_flux")
                    && let Some(pwr) = analysis_map::eval_fn0(p.project, p.case, bc, "P")
                    && pwr >= 0.0
                {
                    let wetted_area = (4.0 * (a + b) * length).max(1e-9);
                    q_wall = pwr / wetted_area;
                }
            }
            "temperature_bc" | "th_temperature" | "convection_bc" | "th_convection" => {
                if !analysis_map::is_param_driven(p.comp, "t_inlet")
                    && let Some(t) = analysis_map::eval_comp_temp(p.project, p.case, bc)
                {
                    t_inlet = t;
                    t_from_thermal = true;
                }
            }
            "cfd_inlet" => {
                if !t_from_thermal
                    && !analysis_map::is_param_driven(p.comp, "t_inlet")
                    && let Some(t) = analysis_map::eval_fn0(p.project, p.case, bc, "T")
                    && t > 0.0
                {
                    t_inlet = t;
                }
            }
            _ => {}
        }
    }

    // Extract transverse B-field from connected magnetic source/domain when explicitly set
    if !analysis_map::is_param_driven(p.comp, "b_field") {
        let mag_comps = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["magnetic"],
            &["mag_magnet", "mag_domain_2d", "mag_domain_3d", "mag_domain_axi"],
        );
        for mc in &mag_comps {
            if let Some(br) = analysis_map::eval_explicit_num(p.project, p.case, mc, "Br")
                .or_else(|| analysis_map::eval_explicit_num(p.project, p.case, mc, "B_ext"))
                && br >= 0.0
            {
                b_field = br;
                break;
            }
        }
    }

    let duct = MhdBlanketDuct {
        fluid,
        length_m: length,
        half_height_a_m: a,
        half_width_b_m: b,
        wall_conductance_c_h: c_h,
        b_field_t: b_field,
        wall_heat_flux_w_m2: q_wall,
        volumetric_nuclear_heat_w_m3: q_vol,
        t_inlet_k: t_inlet,
        mass_flow_kg_s: mdot,
        n_axial,
    };

    let sol = duct.solve();

    let area = 4.0 * a * b;
    let t_mid = sol.t_bulk_k[sol.t_bulk_k.len() / 2];
    let props_mid = fluid.props(t_mid);
    let u_mean = mdot / (props_mid.rho_kg_m3 * area);
    let ha_mid = hartmann_number(b_field, a, props_mid.sigma_s_m, props_mid.mu_pa_s);
    let re_m = magnetic_reynolds(u_mean, a, props_mid.sigma_s_m);

    // 1D exact Hartmann velocity profile across y/a in [-1, 1]
    let n_prof = 41usize;
    let y_norm: Vec<f64> = (0..n_prof).map(|i| -1.0 + 2.0 * (i as f64) / ((n_prof - 1) as f64)).collect();
    let u_prof: Vec<f64> =
        y_norm.iter().map(|&eta| hartmann_channel_exact(eta * a, a, ha_mid, u_mean, props_mid.mu_pa_s).0).collect();

    push_curve(res, comp, "T_bulk(x)", "axial position x", "m", "K", sol.x_m.clone(), sol.t_bulk_k.clone());
    push_curve(res, comp, "T_wall(x)", "axial position x", "m", "K", sol.x_m.clone(), sol.t_wall_k.clone());
    push_curve(res, comp, "Hartmann velocity u(y/a)", "y / a", "-", "m/s", y_norm, u_prof);

    let t_out_bulk = sol.t_outlet_k;
    let t_wall_peak = sol.t_wall_k.iter().copied().fold(t_inlet, f64::max);

    push_metric(res, comp, "Hartmann number", sol.hartmann, "-");
    push_metric(res, comp, "Stuart number", sol.stuart, "-");
    push_metric(res, comp, "magnetic Reynolds number", re_m, "-");
    push_metric(res, comp, "pressure drop", sol.dp_total_pa, "Pa");
    push_metric(res, comp, "pumping power", sol.pumping_power_w, "W");
    push_metric(res, comp, "heat removed", sol.heat_removed_w, "W");
    push_metric(res, comp, "outlet bulk temperature", t_out_bulk, "K");
    push_metric(res, comp, "peak wall temperature", t_wall_peak, "K");

    push_scalar_channel(res, comp, "Hartmann number", "-", sol.hartmann);
    push_scalar_channel(res, comp, "pressure drop", "Pa", sol.dp_total_pa);
    push_scalar_channel(res, comp, "outlet bulk T", "K", t_out_bulk);
    push_scalar_channel(res, comp, "peak wall T", "K", t_wall_peak);

    if solve_2d {
        let ny = 16usize;
        let nz = 16usize;
        let s2d = MhdDuctSolver2d { half_height_a_m: a, half_width_b_m: b, ny, nz, c_hartmann: c_h, c_side: 0.0 };
        let r2d = s2d.solve(b_field, u_mean, props_mid)?;
        push_metric(res, comp, "2D peak-to-mean velocity", r2d.peak_to_mean_velocity, "-");
        push_metric(res, comp, "2D pressure gradient", r2d.dp_dx_pa_m, "Pa/m");

        // Build structured cell-wise 2D velocity field on quarter-duct [0, b] x [0, a]
        let dy = a / ny as f64;
        let dz = b / nz as f64;
        let mut nodes_2d = Vec::with_capacity(4 * ny * nz);
        let mut tris = Vec::with_capacity(2 * ny * nz);
        let mut vals = Vec::with_capacity(4 * ny * nz);
        for iy in 0..ny {
            for iz in 0..nz {
                let y0 = (iy as f64 * dy) as f32;
                let y1 = ((iy + 1) as f64 * dy) as f32;
                let z0 = (iz as f64 * dz) as f32;
                let z1 = ((iz + 1) as f64 * dz) as f32;
                let base = nodes_2d.len() as u32;
                nodes_2d.extend([[z0, y0], [z1, y0], [z1, y1], [z0, y1]]);
                tris.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
                let u = r2d.u_m_s[iy * nz + iz] as f32;
                vals.extend([u; 4]);
            }
        }
        res.pde_fields.push(crate::pde::field2d::PdeFieldViz {
            comp: comp.into(),
            field: "axial velocity u(z, y)".into(),
            unit: "m/s".into(),
            axis: String::new(),
            nodes: nodes_2d,
            tris,
            outline: vec![
                [[0.0, 0.0], [b as f32, 0.0]],
                [[b as f32, 0.0], [b as f32, a as f32]],
                [[b as f32, a as f32], [0.0, a as f32]],
                [[0.0, a as f32], [0.0, 0.0]],
            ],
            frames: vec![crate::pde::field2d::PdeFrame { t: 0.0, label: String::new(), values: vals }],
        });
    }

    log(format!(
        "{comp}: {fluid_str} MHD duct (B = {b_field:.2} T, c_H = {c_h:.3}): Ha = {:.1}, dP = {:.1} Pa, T_out = {t_out_bulk:.2} K, T_wall_max = {t_wall_peak:.2} K",
        sol.hartmann, sol.dp_total_pa
    ));
    Ok(())
}

fn run_point_kinetics(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let kp = ThPointKineticsParams::try_read(p)?;
    let mode = kp.mode;
    let decay_mode = mode.starts_with("Decay-heat");

    let mut p0 = kp.p0;
    let rho_step_dollars = kp.rho_step_dollars;
    let alpha_fuel = kp.alpha_fuel;
    let alpha_coolant = kp.alpha_coolant;
    let lambda_gen = kp.lambda_gen;
    let t_operation = kp.t_operation;
    let duration = kp.duration;
    let dt = kp.dt;

    let mut delta_z_m = kp.loop_height;
    let mut loop_length_m = kp.loop_length;
    let mut flow_area_m2 = kp.flow_area;
    let mut k_loss_total = kp.k_loss;
    let mut hx_ua_w_k = kp.hx_ua;
    let mut t_sink_k = kp.t_sink;

    let mut t_sink_from_thermal = false;
    // Extract heat-sink temperature, heat exchanger UA, and thermal power from wired thermal/liquid items
    let th_comps = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["thermal", "liquid"],
        &[
            "temperature_bc",
            "th_temperature",
            "convection_bc",
            "th_convection",
            "th_conduction",
            "th_heat_source",
            "hyd_ambient",
            "hyd_tank",
        ],
    );
    for tc in &th_comps {
        match tc.kind.as_str() {
            "temperature_bc" | "th_temperature" | "hyd_ambient" | "hyd_tank" => {
                if !analysis_map::is_param_driven(p.comp, "t_sink")
                    && let Some(t) = analysis_map::eval_comp_temp(p.project, p.case, tc)
                {
                    t_sink_k = t;
                    t_sink_from_thermal = true;
                }
            }
            "th_conduction" | "th_convection" => {
                if !analysis_map::is_param_driven(p.comp, "hx_ua")
                    && let Some(ua) = analysis_map::eval_thermal_ua(p.project, p.case, tc)
                {
                    hx_ua_w_k = ua;
                }
                if tc.kind == "th_convection"
                    && !t_sink_from_thermal
                    && !analysis_map::is_param_driven(p.comp, "t_sink")
                    && let Some(t) = analysis_map::eval_comp_temp(p.project, p.case, tc)
                {
                    t_sink_k = t;
                    t_sink_from_thermal = true;
                }
            }
            "convection_bc" => {
                if !analysis_map::is_param_driven(p.comp, "t_sink")
                    && let Some(t) = analysis_map::eval_comp_temp(p.project, p.case, tc)
                {
                    t_sink_k = t;
                    t_sink_from_thermal = true;
                }
            }
            "th_heat_source" => {
                if !analysis_map::is_param_driven(p.comp, "p0")
                    && let Some(pw) = analysis_map::eval_fn0(p.project, p.case, tc, "P")
                    && pw > 0.0
                {
                    p0 = pw;
                }
            }
            _ => {}
        }
    }

    // Extract coolant thermophysical properties (rho0, cp, beta_th) and reference temperature from
    // flow domains / inlets wired to `fluid` (`cfd_domain`, `cfd_inlet`, `fvm_flow_2d`).
    let default_ts = ThermosyphonConfig::default();
    let mut rho0_kg_m3 = default_ts.rho0_kg_m3;
    let mut beta_th_1_k = default_ts.beta_th_1_k;
    let mut cp_j_kg_k = default_ts.cp_j_kg_k;
    let mut fluid_imported = false;
    let fluid_comps =
        analysis_map::connected_by_kinds(p.project, p.comp.id, &["fluid"], &["cfd_domain", "cfd_inlet", "fvm_flow_2d"]);
    for fc in &fluid_comps {
        match fc.kind.as_str() {
            "cfd_domain" => {
                let preset = analysis_map::eval_comp_choice(p.project, p.case, fc, "fluid");
                if let Some([r_p, _nu_p, _k_p, cp_p, b_p]) = crate::cfd::defs::fluid_props(&preset) {
                    rho0_kg_m3 = r_p;
                    cp_j_kg_k = cp_p;
                    beta_th_1_k = b_p;
                    fluid_imported = true;
                } else {
                    if let Some(r_c) = analysis_map::eval_explicit_num(p.project, p.case, fc, "rho")
                        && r_c > 0.0
                    {
                        rho0_kg_m3 = r_c;
                        fluid_imported = true;
                    }
                    if let Some(cp_c) = analysis_map::eval_explicit_num(p.project, p.case, fc, "cp")
                        && cp_c > 0.0
                    {
                        cp_j_kg_k = cp_c;
                        fluid_imported = true;
                    }
                    if let Some(b_c) = analysis_map::eval_explicit_num(p.project, p.case, fc, "beta")
                        && b_c > 0.0
                    {
                        beta_th_1_k = b_c;
                        fluid_imported = true;
                    }
                }
                if !t_sink_from_thermal
                    && !analysis_map::is_param_driven(p.comp, "t_sink")
                    && let Some(t0_c) = analysis_map::eval_explicit_num(p.project, p.case, fc, "T0")
                    && t0_c > 0.0
                {
                    t_sink_k = t0_c;
                }
            }
            "cfd_inlet" => {
                if !t_sink_from_thermal
                    && !analysis_map::is_param_driven(p.comp, "t_sink")
                    && let Some(t_inl) = analysis_map::eval_fn0(p.project, p.case, fc, "T")
                    && t_inl > 0.0
                {
                    t_sink_k = t_inl;
                }
            }
            "fvm_flow_2d" => {
                if let Some(r_c) = analysis_map::eval_explicit_num(p.project, p.case, fc, "rho")
                    && r_c > 0.0
                {
                    rho0_kg_m3 = r_c;
                    fluid_imported = true;
                }
                if let Some(cp_c) = analysis_map::eval_explicit_num(p.project, p.case, fc, "cp")
                    && cp_c > 0.0
                {
                    cp_j_kg_k = cp_c;
                    fluid_imported = true;
                }
                if let Some(b_c) = analysis_map::eval_explicit_num(p.project, p.case, fc, "beta")
                    && b_c > 0.0
                {
                    beta_th_1_k = b_c;
                    fluid_imported = true;
                }
                if !t_sink_from_thermal
                    && !analysis_map::is_param_driven(p.comp, "t_sink")
                    && let Some(t_in_c) = analysis_map::eval_explicit_num(p.project, p.case, fc, "t_in")
                    && t_in_c > 0.0
                {
                    t_sink_k = t_in_c;
                }
            }
            _ => {}
        }
    }

    // Extract natural-circulation loop geometry from connected hyd_pipe components
    let pipes = analysis_map::connected_by_kinds(p.project, p.comp.id, &["liquid", "thermal"], &["hyd_pipe"]);
    if !pipes.is_empty() {
        let mut total_len = 0.0_f64;
        let mut max_dz = 0.0_f64;
        let mut total_k = 0.0_f64;
        let mut area_opt: Option<f64> = None;
        for pipe in &pipes {
            if let Some(l) = analysis_map::eval_explicit_num(p.project, p.case, pipe, "len")
                && l > 0.0
            {
                total_len += l;
            }
            if let Some(dz) = analysis_map::eval_explicit_num(p.project, p.case, pipe, "dz") {
                max_dz = max_dz.max(dz.abs());
            }
            if let Some(km) = analysis_map::eval_explicit_num(p.project, p.case, pipe, "k_minor")
                && km > 0.0
            {
                total_k += km;
            }
            if area_opt.is_none()
                && let Some(d_mm) = analysis_map::eval_explicit_num(p.project, p.case, pipe, "d")
                && d_mm > 0.0
            {
                let d_m = d_mm * 1e-3;
                area_opt = Some(std::f64::consts::FRAC_PI_4 * d_m * d_m);
            }
        }
        if total_len > 0.0 && !analysis_map::is_param_driven(p.comp, "loop_length") {
            loop_length_m = total_len;
        }
        if max_dz > 0.0 && !analysis_map::is_param_driven(p.comp, "loop_height") {
            delta_z_m = max_dz;
        }
        if let Some(a_pipe) = area_opt
            && !analysis_map::is_param_driven(p.comp, "flow_area")
        {
            flow_area_m2 = a_pipe;
        }
        if total_k > 0.0 && !analysis_map::is_param_driven(p.comp, "k_loss") {
            k_loss_total = total_k;
        }
    }

    let cap_scale = if fluid_imported {
        ((rho0_kg_m3 * cp_j_kg_k) / (default_ts.rho0_kg_m3 * default_ts.cp_j_kg_k)).max(1e-3)
    } else {
        1.0
    };
    let ts_cfg = ThermosyphonConfig {
        delta_z_m,
        loop_length_m,
        flow_area_m2,
        k_loss_total,
        rho0_kg_m3,
        beta_th_1_k,
        cp_j_kg_k,
        hx_ua_w_k,
        t_sink_k,
        c_hot_leg_j_k: default_ts.c_hot_leg_j_k * cap_scale,
        c_cold_leg_j_k: default_ts.c_cold_leg_j_k * cap_scale,
    };

    let n_steps = (duration / dt).round().max(1.0) as usize;
    let mut times = Vec::with_capacity(n_steps + 1);
    let mut norm_powers = Vec::with_capacity(n_steps + 1);
    let mut powers_w = Vec::with_capacity(n_steps + 1);
    let mut cool_temps = Vec::with_capacity(n_steps + 1);
    let mut fuel_temps = Vec::with_capacity(n_steps + 1);
    let mut flows = Vec::with_capacity(n_steps + 1);
    let mut reactivities = Vec::with_capacity(n_steps + 1);

    let beta_tot: f64 = KEEPIN_U235_6GROUP.iter().map(|g| g.beta).sum();
    let rho_ext = rho_step_dollars * beta_tot;

    if decay_mode {
        let decay = DecayHeatCurve::WignerWay { t_operation_s: t_operation };
        let q_init = decay.power_w(p0, 1.0);
        let m_ss_init = ts_cfg.steady_state_flow_kg_s(q_init);
        let t_c0 = ts_cfg.t_sink_k + q_init / ts_cfg.hx_ua_w_k;
        let t_h0 = t_c0 + q_init / (m_ss_init * ts_cfg.cp_j_kg_k).max(1.0);
        let mut loop_sol = ThermosyphonLoop::new(ts_cfg.clone(), m_ss_init, 0.5 * (t_h0 + t_c0));
        loop_sol.t_hot_k = t_h0;
        loop_sol.t_cold_k = t_c0;

        times.push(0.0);
        norm_powers.push(decay.fraction(1.0));
        powers_w.push(q_init);
        cool_temps.push(0.5 * (t_h0 + t_c0));
        fuel_temps.push(t_h0);
        flows.push(m_ss_init);
        reactivities.push(0.0);

        for k in 0..n_steps {
            if cancel.load(Ordering::Relaxed) {
                return Err(STOPPED.into());
            }
            let t_now = (k + 1) as f64 * dt;
            let frac = decay.fraction(t_now);
            let q = p0 * frac;
            let st = loop_sol.step(q, dt);
            times.push(st.time_s);
            norm_powers.push(frac);
            powers_w.push(q);
            cool_temps.push(0.5 * (st.t_hot_k + st.t_cold_k));
            fuel_temps.push(st.t_hot_k);
            flows.push(st.mdot_kg_s);
            reactivities.push(0.0);
            progress((k + 1) as f32 / n_steps as f32);
        }

        let q_end = powers_w.last().copied().unwrap_or(0.0);
        let m_ss_end = ts_cfg.steady_state_flow_kg_s(q_end);
        push_metric(res, comp, "analytical steady-state flow", m_ss_end, "kg/s");
    } else {
        // Initialize passive thermosyphon + fuel at exact equilibrium for nominal power P0
        let m_ss_0 = ts_cfg.steady_state_flow_kg_s(p0);
        let t_c0 = ts_cfg.t_sink_k + p0 / ts_cfg.hx_ua_w_k;
        let t_h0 = t_c0 + p0 / (m_ss_0 * ts_cfg.cp_j_kg_k).max(1.0);
        let t_cool0 = 0.5 * (t_h0 + t_c0);
        let mut pk_params = PointKineticsParams {
            groups: KEEPIN_U235_6GROUP.to_vec(),
            lambda_gen_s: lambda_gen,
            p0_w: p0,
            alpha_fuel_1_k: alpha_fuel,
            alpha_coolant_1_k: alpha_coolant,
            t_coolant_ref_k: t_cool0,
            ..PointKineticsParams::default()
        };
        pk_params.t_fuel_ref_k = t_cool0 + p0 / pk_params.fuel_coolant_ua_w_k;

        let mut pk = PointKineticsSolver::new(pk_params, 1.0);
        let mut loop_sol = ThermosyphonLoop::new(ts_cfg.clone(), m_ss_0, t_cool0);
        loop_sol.t_hot_k = t_h0;
        loop_sol.t_cold_k = t_c0;

        times.push(0.0);
        norm_powers.push(1.0);
        powers_w.push(p0);
        cool_temps.push(t_cool0);
        fuel_temps.push(pk.t_fuel_k);
        flows.push(m_ss_0);
        reactivities.push(rho_step_dollars);

        for k in 0..n_steps {
            if cancel.load(Ordering::Relaxed) {
                return Err(STOPPED.into());
            }
            let t_cool_avg = 0.5 * (loop_sol.t_hot_k + loop_sol.t_cold_k);
            let pk_st = pk.step_ros2(rho_ext, t_cool_avg, dt);
            let q_to_coolant = pk.params.fuel_coolant_ua_w_k * (pk_st.t_fuel_k - t_cool_avg);
            let ts_st = loop_sol.step(q_to_coolant.max(0.0), dt);
            times.push(pk_st.time_s);
            norm_powers.push(pk_st.norm_power);
            powers_w.push(pk_st.power_w);
            cool_temps.push(0.5 * (ts_st.t_hot_k + ts_st.t_cold_k));
            fuel_temps.push(pk_st.t_fuel_k);
            flows.push(ts_st.mdot_kg_s);
            reactivities.push(pk_st.reactivity_dollars);
            progress((k + 1) as f32 / n_steps as f32);
        }

        let pj = prompt_jump_ratio(rho_ext, beta_tot);
        push_metric(res, comp, "prompt jump ratio", pj, "-");
        if rho_ext > 0.0 {
            let omega = inhour_omega(rho_ext, lambda_gen, &KEEPIN_U235_6GROUP);
            push_metric(res, comp, "Inhour asymptotic rate", omega, "1/s");
        }
        push_metric(res, comp, "analytical steady-state flow", m_ss_0, "kg/s");
    }

    let n_final = norm_powers.last().copied().unwrap_or(1.0);
    let n_peak = norm_powers.iter().copied().fold(0.0_f64, f64::max);
    let t_cool_final = cool_temps.last().copied().unwrap_or(ts_cfg.t_sink_k);
    let flow_final = flows.last().copied().unwrap_or(0.0);

    push_series(res, comp, "normalized power", "-", &times, &norm_powers);
    push_series(res, comp, "thermal power", "W", &times, &powers_w);
    push_series(res, comp, "coolant T", "K", &times, &cool_temps);
    push_series(res, comp, "fuel T", "K", &times, &fuel_temps);
    push_series(res, comp, "natural circulation flow", "kg/s", &times, &flows);
    push_series(res, comp, "reactivity", "$", &times, &reactivities);

    push_curve(res, comp, "normalized power", "time", "s", "-", times.clone(), norm_powers);
    push_curve(res, comp, "coolant T", "time", "s", "K", times.clone(), cool_temps);
    push_curve(res, comp, "natural circulation flow", "time", "s", "kg/s", times, flows);

    push_metric(res, comp, "final normalized power", n_final, "-");
    push_metric(res, comp, "peak normalized power", n_peak, "-");
    push_metric(res, comp, "final coolant T", t_cool_final, "K");
    push_metric(res, comp, "final natural circulation flow", flow_final, "kg/s");
    push_metric(res, comp, "coolant density", ts_cfg.rho0_kg_m3, "kg/m^3");
    push_metric(res, comp, "coolant specific heat", ts_cfg.cp_j_kg_k, "J/(kg K)");
    push_metric(res, comp, "coolant thermal expansion", ts_cfg.beta_th_1_k, "1/K");

    log(format!(
        "{comp}: {mode} (duration {duration:.1} s): n_peak = {n_peak:.3}, n_final = {n_final:.3}, T_cool = {t_cool_final:.2} K, mdot = {flow_final:.3} kg/s"
    ));
    Ok(())
}

/// Runs every `mhd_blanket_duct` and `th_point_kinetics` component in `project`.
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_mhd(&c.kind)).collect();
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        let p = P { comp, project, case };
        let mut sub = |f: f32| progress((i as f32 + f.clamp(0.0, 1.0)) / n as f32);
        match comp.kind.as_str() {
            MHD_BLANKET_DUCT => run_mhd_blanket_duct(&p, res, log)?,
            TH_POINT_KINETICS => run_point_kinetics(&p, res, cancel, &mut sub, log)?,
            _ => {}
        }
    }
    progress(1.0);
    Ok(())
}

/// Convenience standalone runner constructing an empty `CaseResult` and executing [`run`].
pub fn run_standalone(project: &Project, case: usize) -> Result<CaseResult, String> {
    let mut res = crate::run::empty_result(project, case);
    let cancel = AtomicBool::new(false);
    let mut logs = Vec::new();
    run(project, case, &mut res, &cancel, &mut |_| {}, &mut |s| logs.push(s))?;
    res.log = logs;
    Ok(res)
}
