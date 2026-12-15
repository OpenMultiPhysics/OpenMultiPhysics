//! Coupled `gas_volume` <-> `fe_shell` internal pneumatic cavity driver ([`PneumaticCavityDriver`])
//! and model-map study components for soft pneumatic bending actuators (`soft_pneumatic_actuator`)
//! and superelastic Nitinol vascular stents (`soft_nitinol_stent`).
//!
//! | Kind | Physics core | Outputs |
//! |---|---|---|
//! | `soft_pneumatic_actuator` | Coupled compressible ideal-gas cavity + hyperelastic shell bending ([`PneumaticCavityDriver`], [`super::pneumatic_cavity`]) | `gauge pressure (Pa)`, `curvature (1/m)`, `tip angle (rad)`, `cavity volume (m^3)`, `gas mass (kg)`, `blocked force (N)` |
//! | `soft_nitinol_stent` | Brinson / Auricchio superelastic NiTi SMA radial deployment ([`super::nitinol`]) | RRF (crimp) & COF (deploy) radial force curves, radial pressure, martensite fraction, hysteresis loop |
//!
//! # Governing equations (SI units)
//!
//! * **Coupled Compressible Pneumatic Cavity (`PneumaticCavityDriver` / `soft_pneumatic_actuator`)** —
//!   Polygerinos et al. (2015); Ogden (1997):
//!   Enforces simultaneous ideal-gas state and hyperelastic shell follower-pressure bending equilibrium:
//!   $$P_{\text{abs}}\,V(\kappa) = m R T, \qquad
//!     M_{\text{el}}(\kappa) = \int \sigma_{\text{hyper}}(\lambda(y))\,y\,b\,\mathrm{d}y + EI\,\kappa = (P_{\text{abs}} - P_{\text{atm}})\,A_{\text{cav}}\,e_{\text{arm}},$$
//!   with deformed cavity volume $V(\kappa) = V_0 (1 + \alpha_V \kappa L)$ and mass conservation
//!   $\mathrm{d}m / \mathrm{d}t = \dot{m}_{\text{in}}$ (either external `gas_volume` mass flow or
//!   isentropic choked/subsonic orifice flow, $\gamma = 1.4$). The resulting gauge traction
//!   $p_{\text{shell}} = P_{\text{abs}} - P_{\text{atm}}$ acts as a follower pressure normal to the
//!   deformed elastomeric `fe_shell` wall, doing incremental boundary work $\delta W = P_{\text{gauge}}\,\mathrm{d}V$.
//!
//! * **Superelastic Nitinol Stent (`soft_nitinol_stent`)** — Brinson (1993); Auricchio & Taylor (1997);
//!   Duerig et al. (1999):
//!   1D incremental return-mapping SMA constitutive law with Reuss compliance
//!   $S(\xi) = (1 - \xi)/E_A + \xi/E_M$, Clausius–Clapeyron transformation thresholds
//!   $\sigma_s^{AM}(T) = C_M(T - M_s)$, $\sigma_s^{MA}(T) = C_A(T - A_s)$, integrated across
//!   rectangular V-crown strut fibers to yield Radial Resistive Force (RRF, crimping) and Chronic
//!   Outward Force (COF, self-expanding deployment) with positive superelastic hysteresis.

use super::nitinol::{NitinolParams, NitinolStent, simulate_uniaxial_cycle};
use super::pneumatic_cavity::{HyperelasticModel, PneumaticBendingActuator, PneumaticEquilibrium};
use crate::assemble::P;
use crate::library::{Cat, CompDef, Dim, Domain, Physics, Side, choice, int, interface, num};
use crate::model::{Component, Project, Value};
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain};
use crate::validate::{Issue, analysis_map};
use std::sync::atomic::{AtomicBool, Ordering};

pub const SOFT_PNEUMATIC: &str = "soft_pneumatic_actuator";
pub const SOFT_NITINOL_STENT: &str = "soft_nitinol_stent";

/// All soft-mechanics / biomedical model-map component kinds.
pub const KINDS: &[&str] = &[SOFT_PNEUMATIC, SOFT_NITINOL_STENT];

pub const PNEU_MODES: &[&str] = &[
    "Transient pneumatic charging",
    "Pressure sweep (quasi-static)",
];
pub const ELASTOMER_PRESETS: &[&str] = &[
    "Dragon Skin 10 (150 kPa)",
    "Ecoflex 00-30 (45 kPa)",
    "Custom Neo-Hookean",
];

pub fn is_soft(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_soft(p: &Project) -> bool {
    p.components.iter().any(|c| is_soft(&c.kind))
}

/// Whether the model is driven exclusively by `soft_*` analysis components (standalone or wired
/// to physical parts, thermal BCs, gas sources, and fluid domains on the model map).
pub fn soft_only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, is_soft)
}

/// Physics filter classification for library panels.
pub fn physics(kind: &str) -> Vec<Physics> {
    match kind {
        SOFT_PNEUMATIC => vec![Physics::Fluids, Physics::Mechanics],
        SOFT_NITINOL_STENT => vec![Physics::Mechanics, Physics::Thermal],
        _ => vec![Physics::Mechanics],
    }
}

/// Model-reference notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        SOFT_PNEUMATIC => "Coupled compressible pneumatic cavity and hyperelastic elastomeric bending actuator study (PneuNet / fiber-reinforced soft finger).\n\n\
- Coupled gas-structure equilibrium: simultaneously satisfies ideal-gas chamber state $P_{\\text{abs}} V(\\kappa) = m R T$ and hyperelastic Neo-Hookean / Ogden shell follower-pressure bending balance $M_{\\text{el}}(\\kappa) = P_{\\text{gauge}} A_{\\text{cav}} e_{\\text{arm}}$.\n\
- Transient charging: RK2 midpoint integration of choked / subsonic isentropic orifice inflow ($\\gamma = 1.4$) with continuous cavity volume expansion $V(\\kappa)$.\n\
- Outputs: gauge pressure (Pa), curvature (1/m), tip angle (rad), cavity volume (m³), enclosed gas mass (kg), blocked tip force (N), and ideal-gas closure residual.\n\
- Runs on its own (standalone study component; programmatic step coupling via PneumaticCavityDriver).",
        SOFT_NITINOL_STENT => "Superelastic Nitinol (NiTi) shape-memory alloy self-expanding vascular stent radial deployment study.\n\n\
- Constitutive law: 1D Brinson / Auricchio incremental return-mapping superelasticity with Reuss compliance $S(\\xi) = (1 - \\xi)/E_A + \\xi/E_M$ and Clausius–Clapeyron temperature-dependent transformation plateaus.\n\
- Ring-strut mechanics: through-thickness fiber integration over rectangular V-crown hinges during catheter crimping (Radial Resistive Force, RRF) and arterial deployment (Chronic Outward Force, COF).\n\
- Outputs: RRF and COF radial force and radial contact pressure vs diameter, outer-fiber martensite fraction, uniaxial stress-strain hysteresis loop, and superelastic energy dissipation.\n\
- Runs on its own (standalone study component).",
        _ => "",
    }
}

// ------------------------------------------------------------------------------------ step-coupled gas_volume <-> fe_shell driver

/// Instantaneous coupled state of the internal pneumatic cavity (`gas_volume` <-> `fe_shell`).
#[derive(Debug, Clone, Copy)]
pub struct PneumaticCavityState {
    pub time_s: f64,
    /// Enclosed ideal-gas mass `m` [kg].
    pub gas_mass_kg: f64,
    /// Chamber gas temperature `T` [K].
    pub temperature_k: f64,
    /// Absolute cavity pressure `P_abs` [Pa].
    pub abs_pressure_pa: f64,
    /// Gauge follower pressure acting on the inner elastomeric shell wall `P_gauge` [Pa].
    pub gauge_pressure_pa: f64,
    /// Deformed cavity internal volume `V(kappa)` [m³].
    pub cavity_volume_m3: f64,
    /// Instantaneous cavity volume expansion rate `dV/dt` [m³/s] (returned to `gas_volume`).
    pub dv_dt_m3_s: f64,
    /// Constant-curvature arc bending `kappa` [1/m].
    pub curvature_inv_m: f64,
    /// Tip bending angle `theta = kappa * L` [rad].
    pub tip_angle_rad: f64,
    /// Tip position `[x_tip, y_tip]` [m].
    pub tip_pos_m: [f64; 2],
    /// Follower bending moment `M_p = P_gauge * A_cav * e_arm` [N·m].
    pub follower_moment_nm: f64,
    /// Tip blocked contact force [N].
    pub blocked_force_n: f64,
    /// Cumulative boundary pressure-volume work `integral P_gauge dV` [J].
    pub pv_work_j: f64,
}

/// Step-coupled `gas_volume` <-> `fe_shell` internal pneumatic cavity driver.
///
/// Couples compressible ideal-gas mass conservation (`P_abs * V(kappa) = m * R * T`) with
/// follower-pressure hyperelastic bending shell equilibrium (`M_el(kappa) = P_gauge * A_cav * e_arm`).
#[derive(Debug, Clone)]
pub struct PneumaticCavityDriver {
    pub actuator: PneumaticBendingActuator,
    pub state: PneumaticCavityState,
}

impl PneumaticCavityDriver {
    /// Initializes the cavity at atmospheric pressure (`P_gauge = 0`, `kappa = 0`, `V = V_0`).
    pub fn new(actuator: PneumaticBendingActuator) -> Self {
        let mass0 = actuator.p_atm_pa * actuator.rest_volume_m3
            / (actuator.r_gas * actuator.temperature_k).max(1e-12);
        let state = PneumaticCavityState {
            time_s: 0.0,
            gas_mass_kg: mass0,
            temperature_k: actuator.temperature_k,
            abs_pressure_pa: actuator.p_atm_pa,
            gauge_pressure_pa: 0.0,
            cavity_volume_m3: actuator.rest_volume_m3,
            dv_dt_m3_s: 0.0,
            curvature_inv_m: 0.0,
            tip_angle_rad: 0.0,
            tip_pos_m: [actuator.length_m, 0.0],
            follower_moment_nm: 0.0,
            blocked_force_n: 0.0,
            pv_work_j: 0.0,
        };
        Self { actuator, state }
    }

    /// Current follower gauge pressure traction [Pa] acting normal to the inner `fe_shell` surface.
    pub fn shell_follower_traction(&self) -> f64 {
        self.state.gauge_pressure_pa
    }

    /// Solves the simultaneous nonlinear coupled gas-shell equilibrium for a given chamber
    /// `gas_mass_kg` [kg] and `temp_k` [K]:
    /// `F(P_g) = (P_atm + P_g) * V(kappa(P_g)) - m * R * T = 0`.
    pub fn solve_coupled_equilibrium(
        &self,
        gas_mass_kg: f64,
        temp_k: f64,
        p_guess_pa: f64,
    ) -> Result<PneumaticEquilibrium, String> {
        let m = gas_mass_kg.max(1e-15);
        let t = temp_k.max(100.0);
        let mrt = m * self.actuator.r_gas * t;

        let mut pg = p_guess_pa.max(-0.95 * self.actuator.p_atm_pa);
        for _ in 0..50 {
            let eq = self.actuator.solve_equilibrium(pg)?;
            let res = eq.abs_pressure_pa * eq.cavity_volume_m3 - mrt;
            if res.abs() <= 1e-12 * mrt.max(1.0) {
                return Ok(eq);
            }
            let dp = (1e-4 * pg.abs()).max(1.0);
            let eq_hi = self.actuator.solve_equilibrium(pg + dp)?;
            let res_hi = eq_hi.abs_pressure_pa * eq_hi.cavity_volume_m3 - mrt;
            let d_res = (res_hi - res) / dp;
            if d_res.abs() < 1e-18 {
                let p_ideal = mrt / eq.cavity_volume_m3 - self.actuator.p_atm_pa;
                pg = 0.5 * (pg + p_ideal);
            } else {
                let step = (res / d_res).clamp(-2.0e5, 2.0e5);
                pg = (pg - step).max(-0.95 * self.actuator.p_atm_pa);
            }
        }
        self.actuator.solve_equilibrium(pg)
    }

    /// Advances the coupled cavity by `dt_s` under an externally supplied `gas_volume` mass flow
    /// rate `mdot_in_kg_s` [kg/s] (positive = charging, negative = venting) at temperature `temp_k` [K].
    pub fn step_mass_flow(
        &mut self,
        mdot_in_kg_s: f64,
        temp_k: f64,
        dt_s: f64,
    ) -> Result<PneumaticCavityState, String> {
        if !(dt_s > 0.0 && dt_s.is_finite()) {
            return Err("dt_s must be positive and finite".into());
        }
        let m_new = (self.state.gas_mass_kg + mdot_in_kg_s * dt_s).max(1e-12);
        let t_new = temp_k.max(100.0);
        let prev_v = self.state.cavity_volume_m3;
        let prev_pg = self.state.gauge_pressure_pa;
        let eq = self.solve_coupled_equilibrium(m_new, t_new, prev_pg)?;
        let dv = eq.cavity_volume_m3 - prev_v;
        let dw_pv = 0.5 * (prev_pg + eq.gauge_pressure_pa) * dv;

        self.state = PneumaticCavityState {
            time_s: self.state.time_s + dt_s,
            gas_mass_kg: m_new,
            temperature_k: t_new,
            abs_pressure_pa: eq.abs_pressure_pa,
            gauge_pressure_pa: eq.gauge_pressure_pa,
            cavity_volume_m3: eq.cavity_volume_m3,
            dv_dt_m3_s: dv / dt_s,
            curvature_inv_m: eq.curvature_inv_m,
            tip_angle_rad: eq.tip_angle_rad,
            tip_pos_m: eq.tip_pos_m,
            follower_moment_nm: self.actuator.pressure_moment(eq.gauge_pressure_pa),
            blocked_force_n: eq.blocked_force_n,
            pv_work_j: self.state.pv_work_j + dw_pv,
        };
        Ok(self.state)
    }

    /// Advances the coupled cavity by `dt_s` via RK2 midpoint integration of choked/subsonic
    /// isentropic orifice flow ($\gamma = 1.4$) from a supply manifold at `p_supply_gauge_pa` [Pa]
    /// through effective valve conductance `orifice_cd_a_m2` [m²].
    pub fn step_orifice_supply(
        &mut self,
        p_supply_gauge_pa: f64,
        orifice_cd_a_m2: f64,
        dt_s: f64,
    ) -> Result<PneumaticCavityState, String> {
        if !(dt_s > 0.0 && dt_s.is_finite()) {
            return Err("dt_s must be positive and finite".into());
        }
        let gamma = 1.4_f64;
        let t = self.actuator.temperature_k;
        let r = self.actuator.r_gas;
        let p_sup_abs = (self.actuator.p_atm_pa + p_supply_gauge_pa).max(1.0);
        let crit = (2.0 / (gamma + 1.0)).powf(gamma / (gamma - 1.0));

        let mdot_valve = |p_cav_abs: f64| -> f64 {
            let (p_hi, p_lo, sign) = if p_sup_abs >= p_cav_abs {
                (p_sup_abs, p_cav_abs, 1.0)
            } else {
                (p_cav_abs, p_sup_abs, -1.0)
            };
            let pr = (p_lo / p_hi).clamp(1e-6, 1.0);
            let flux = if pr <= crit {
                p_hi * (gamma / (r * t)).sqrt()
                    * (2.0 / (gamma + 1.0)).powf((gamma + 1.0) / (2.0 * (gamma - 1.0)))
            } else {
                p_hi * (2.0 * gamma / ((gamma - 1.0) * r * t)
                    * (pr.powf(2.0 / gamma) - pr.powf((gamma + 1.0) / gamma)))
                    .max(0.0)
                    .sqrt()
            };
            sign * orifice_cd_a_m2.max(0.0) * flux
        };

        let k1 = mdot_valve(self.state.abs_pressure_pa);
        let m_mid = (self.state.gas_mass_kg + 0.5 * dt_s * k1).max(1e-12);
        let eq_mid = self.solve_coupled_equilibrium(m_mid, t, self.state.gauge_pressure_pa)?;
        let k2 = mdot_valve(eq_mid.abs_pressure_pa);
        self.step_mass_flow(k2, t, dt_s)
    }
}

// ------------------------------------------------------------------------------------ library defs

/// Library definitions for `soft_pneumatic_actuator` and `soft_nitinol_stent`.
pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: SOFT_PNEUMATIC,
            name: "Soft Pneumatic Bending Actuator",
            dim: Dim::D2,
            cat: Cat::Flexible,
            also: &[Dim::D3],
            icon: "PNU",
            chrono: "Soft mechanics: coupled ideal-gas cavity <-> hyperelastic bending shell",
            description: "Coupled compressible pneumatic cavity and hyperelastic elastomeric bending actuator (PneuNet / fiber-reinforced soft finger). Solves simultaneous ideal-gas state P_abs * V(kappa) = m * R * T and follower-pressure Neo-Hookean bending equilibrium during either quasi-static pressure sweeps or transient orifice charging. Wire 'part' to the elastomeric fe_solid/fe_shell/body and 'gas' to a gas_ambient/gas_volume/gas_source supply on the model map (also runs standalone).",
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("gas", Domain::Gas, false, Side::Bottom),
            ],
            params: vec![
                choice("mode", "Analysis mode", "Study", PNEU_MODES, PNEU_MODES[0])
                    .help("Transient pneumatic charging integrates compressible orifice inflow over time; Pressure sweep solves quasi-static bending equilibrium from 0 to p_supply."),
                choice("material", "Elastomer preset", "Material", ELASTOMER_PRESETS, ELASTOMER_PRESETS[0])
                    .help("Hyperelastic elastomer stiffness model for the extensible top wall: Dragon Skin 10 (150 kPa), softer Ecoflex 00-30 (45 kPa), or a custom Neo-Hookean shear modulus."),
                num("mu", "Neo-Hookean shear modulus μ", "Material", "Pa", 150_000.0)
                    .when("material", &ELASTOMER_PRESETS[2..3])
                    .help("Initial shear modulus μ of the incompressible Neo-Hookean elastomer wall (small-strain Young's modulus E ≈ 3μ) [Pa]."),
                num("length", "Active bending length L", "Geometry", "m", 0.10)
                    .help("Active pressurized bending length L of the soft finger; tip angle scales as θ = κ L [m]."),
                num("width", "Cross-section width", "Geometry", "m", 0.020)
                    .help("Out-of-plane cross-section width b of the extensible elastomeric wall [m]."),
                num("wall_offset", "Top wall neutral-axis offset", "Geometry", "m", 0.008)
                    .help("Distance from the strain-limiting bottom neutral axis to the extensible top wall mid-surface [m]."),
                num("wall_thickness", "Extensible wall thickness", "Geometry", "m", 0.0025)
                    .help("Thickness of the extensible elastomeric top wall that stretches during bending [m]."),
                num("cavity_area", "Pressurized cavity area A_cav", "Geometry", "m²", 1.8e-4)
                    .help("Internal cross-sectional area of the pressurized air chamber over which gauge pressure generates axial thrust [m²]."),
                num("moment_arm", "Pressure moment arm e_arm", "Geometry", "m", 0.0055)
                    .help("Centroidal lever arm from the neutral axis to the pressurized cavity, giving bending moment M_p = P_gauge · A_cav · e_arm [m]."),
                num("base_ei", "Strain-limiting base rigidity EI", "Geometry", "N·m²", 1.5e-4)
                    .help("Flexural rigidity EI of the strain-limiting bottom layer resisting curvature [N·m²]."),
                num("rest_volume", "Rest cavity volume V0", "Geometry", "m³", 1.8e-5)
                    .help("Internal pneumatic chamber volume at zero gauge pressure and zero curvature [m³]."),
                num("p_supply", "Supply / peak gauge pressure", "Pneumatics", "Pa", 40_000.0)
                    .help("Supply manifold gauge pressure (Transient charging) or maximum gauge pressure (Pressure sweep) above atmospheric [Pa]."),
                num("orifice_cd_a", "Valve conductance Cd·A", "Pneumatics", "m²", 5.0e-8)
                    .when("mode", &PNEU_MODES[..1])
                    .help("Effective isentropic valve flow area C_d·A controlling choked/subsonic mass inflow rate into the cavity [m²]."),
                num("temp", "Gas temperature", "Pneumatics", "K", 293.15)
                    .help("Isothermal working gas temperature T used in the ideal-gas state P_abs·V(κ) = m R T and orifice mass flux [K]."),
                num("duration", "Charging duration", "Pneumatics", "s", 1.0)
                    .when("mode", &PNEU_MODES[..1])
                    .help("Total simulated time window for transient pneumatic inflation [s]."),
                num("dt", "Time step", "Pneumatics", "s", 0.01)
                    .when("mode", &PNEU_MODES[..1])
                    .help("Fixed RK2 midpoint time step for transient orifice charging (must not exceed duration) [s]."),
                int("n_points", "Pressure sweep points", "Study", 25)
                    .when("mode", &PNEU_MODES[1..2])
                    .help("Number of uniformly spaced gauge pressure samples from 0 to p_supply in quasi-static sweep mode (at least 2)."),
            ],
        },
        CompDef {
            kind: SOFT_NITINOL_STENT,
            name: "Nitinol Superelastic Stent",
            dim: Dim::D3,
            cat: Cat::Flexible,
            also: &[Dim::D2],
            icon: "SMA",
            chrono: "Soft mechanics: Brinson / Auricchio superelastic NiTi stent radial deployment",
            description: "Self-expanding superelastic Nitinol (NiTi) vascular stent radial crimping and deployment study. Integrates 1D Brinson / Auricchio SMA return-mapping across V-crown hinge fibers to compute Radial Resistive Force (RRF during crimping), Chronic Outward Force (COF during deployment), radial contact pressure, martensite transformation fraction, and uniaxial superelastic hysteresis dissipation. Wire 'part' to the stent/vessel fe_solid/body, 'thermal' to a thermal source/sink, and 'fluid' to a flow domain on the model map (also runs standalone).",
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("thermal", Domain::Heat, false, Side::Bottom),
                interface("fluid", Domain::Fluid, false, Side::Right),
            ],
            params: vec![
                num("nominal_diam", "Nominal expanded diameter D_nom", "Stent Geometry", "m", 0.008)
                    .help("Stress-free fully expanded outer diameter of the self-expanding Nitinol stent [m]."),
                num("crimp_diam", "Crimped catheter diameter D_crimp", "Stent Geometry", "m", 0.0025)
                    .help("Target minimum diameter to which the stent is radially crimped before unloading/deployment [m]. Must be smaller than D_nom."),
                num("length", "Axial stent length L", "Stent Geometry", "m", 0.025)
                    .help("Total axial length L of the stent used to convert radial force into radial contact pressure p_r = F_r / (π D L) [m]."),
                num("strut_thickness", "Strut thickness", "Stent Geometry", "m", 0.00018)
                    .help("Radial wall thickness of the laser-cut rectangular V-crown struts [m]."),
                num("strut_width", "Strut width", "Stent Geometry", "m", 0.00014)
                    .help("In-plane bending width of the rectangular V-crown struts; directly governs hinge bending strain and radial force [m]."),
                int("num_crowns", "V-crowns per ring", "Stent Geometry", 10)
                    .help("Number of circumferential V-crown hinge cells around each stent ring (at least 3)."),
                int("num_rings", "Axial rings", "Stent Geometry", 6)
                    .help("Number of repeated axial crown rings along the stent length (at least 1)."),
                num("crown_arm", "Crown hinge arm length", "Stent Geometry", "m", 0.0018)
                    .help("Effective lever-arm length of each V-crown strut from the hinge apex to the inflection point [m]."),
                num("temp", "Deployment temperature", "Nitinol SMA", "K", 310.15)
                    .help("310.15 K (37 °C) body temperature; must exceed A_f (292 K) for full superelastic recovery."),
                num("e_austenite", "Austenite modulus E_A", "Nitinol SMA", "Pa", 60.0e9)
                    .help("Elastic Young's modulus of the parent austenite phase (typical medical NiTi: 50–80 GPa) [Pa]."),
                num("e_martensite", "Martensite modulus E_M", "Nitinol SMA", "Pa", 28.0e9)
                    .help("Elastic Young's modulus of stress-induced detwinned martensite (typical NiTi: 25–40 GPa) [Pa]."),
                num("eps_l", "Max transformation strain ε_L", "Nitinol SMA", "-", 0.05)
                    .help("Maximum recoverable phase-transformation strain along the superelastic plateau (typical NiTi: 0.04–0.07) [-]."),
                int("n_steps", "Diameter steps per phase", "Discretization", 30)
                    .help("Number of radial diameter increments for crimping (RRF) and for deployment (COF), clamped to [12, 200]."),
            ],
        },
    ]
}

// ------------------------------------------------------------------------------------ param helpers

fn local_default(kind: &str, key: &str) -> Option<Value> {
    defs()
        .into_iter()
        .find(|d| d.kind == kind)
        .and_then(|d| d.param(key).map(|p| p.default.clone()))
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

fn p_choice(p: &P<'_>, key: &str) -> String {
    if p.comp.params.contains_key(key) {
        return p.choice(key);
    }
    local_default(&p.comp.kind, key)
        .map(|v| v.display())
        .unwrap_or_default()
}

// ------------------------------------------------------------------------------------ validation

pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_soft(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: u32, msg: String| {
        out.push(Issue { error: true, comp: Some(id), conn: None, msg });
    };
    if !soft_only(project) {
        for c in &comps {
            err(
                out,
                c.id,
                "soft pneumatic / Nitinol stent analysis components must either run standalone or have all other model components wired to them on the model map".into(),
            );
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

        match c.kind.as_str() {
            SOFT_PNEUMATIC => {
                for k in [
                    "length",
                    "width",
                    "wall_offset",
                    "wall_thickness",
                    "cavity_area",
                    "moment_arm",
                    "base_ei",
                    "rest_volume",
                    "p_supply",
                    "temp",
                ] {
                    check_pos(out, k);
                }
                if p_choice(&p, "material") == ELASTOMER_PRESETS[2] {
                    check_pos(out, "mu");
                }
                if p_choice(&p, "mode") == PNEU_MODES[0] {
                    for k in ["orifice_cd_a", "duration", "dt"] {
                        check_pos(out, k);
                    }
                    if let (Ok(dt), Ok(dur)) = (p_num(&p, "dt"), p_num(&p, "duration"))
                        && dt > dur
                    {
                        err(out, c.id, "time step 'dt' must not exceed 'duration'".into());
                    }
                } else if p_int(&p, "n_points").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_points' must be at least 2".into());
                }
            }
            SOFT_NITINOL_STENT => {
                for k in [
                    "nominal_diam",
                    "crimp_diam",
                    "length",
                    "strut_thickness",
                    "strut_width",
                    "crown_arm",
                    "temp",
                    "e_austenite",
                    "e_martensite",
                    "eps_l",
                ] {
                    check_pos(out, k);
                }
                if let (Ok(dc), Ok(dn)) = (p_num(&p, "crimp_diam"), p_num(&p, "nominal_diam"))
                    && !(dc < dn)
                {
                    err(out, c.id, "'crimp_diam' must be strictly smaller than 'nominal_diam'".into());
                }
                if p_int(&p, "num_crowns").unwrap_or(0) < 3 {
                    err(out, c.id, "'num_crowns' must be at least 3".into());
                }
                if p_int(&p, "num_rings").unwrap_or(0) < 1 {
                    err(out, c.id, "'num_rings' must be at least 1".into());
                }
                if p_int(&p, "n_steps").unwrap_or(0) < 12 {
                    err(out, c.id, "'n_steps' must be at least 12".into());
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

fn run_pneumatic_actuator(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let mode = p_choice(p, "mode");
    let mat_choice = p_choice(p, "material");

    // Extract connected elastomeric part (fe_solid / fe_shell / body) and pneumatic supply (gas_*)
    let part_comps = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part"],
        &["fe_solid", "fe_shell", "body"],
    );
    let gas_comps = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["gas"],
        &["gas_ambient", "gas_volume", "gas_source"],
    );
    let press_bcs = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["pressure"]);

    let mut length_m = p_num(p, "length")?;
    let mut width_m = p_num(p, "width")?;
    let mut wall_thickness_m = p_num(p, "wall_thickness")?;
    let mut rest_volume_m3 = p_num(p, "rest_volume")?;
    let mut temp_k = p_num(p, "temp")?;
    let mut p_supply = p_num(p, "p_supply")?;

    // Elastomer geometry & material from connected part (respecting Value::Param)
    let mut mu_from_part: Option<f64> = None;
    if let Some(part) = part_comps.first() {
        if let Some([lx, ly, lz]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "length") {
                let l_dim = lx.max(ly).max(lz);
                if l_dim > 1e-4 {
                    length_m = l_dim;
                }
            }
            if !analysis_map::is_param_driven(p.comp, "width") {
                let mut sorted = [lx, ly, lz];
                sorted.sort_by(|a, b| a.total_cmp(b));
                if sorted[1] > 1e-4 {
                    width_m = sorted[1];
                }
            }
        }
        if part.kind == "fe_shell"
            && !analysis_map::is_param_driven(p.comp, "wall_thickness")
            && let Some(t_sh) = analysis_map::eval_explicit_num(p.project, p.case, part, "t")
                .or_else(|| analysis_map::eval_explicit_num(p.project, p.case, part, "thickness"))
            && t_sh > 1e-5
        {
            wall_thickness_m = t_sh;
        }
        if !analysis_map::is_param_driven(p.comp, "mu")
            && !analysis_map::is_param_driven(p.comp, "material")
            && (mat_choice.starts_with("Custom")
                || !analysis_map::has_non_default_param(p.comp, "material"))
            && let Some(e_mod) = analysis_map::eval_part_material(p.project, p.case, part, "E")
            && e_mod > 1e3
            && e_mod < 5e7
        {
            let nu = analysis_map::eval_part_material(p.project, p.case, part, "nu")
                .filter(|v| *v > 0.0 && *v < 0.5)
                .unwrap_or(0.49);
            mu_from_part = Some(e_mod / (2.0 * (1.0 + nu)));
        }
    }

    // Pneumatic supply pressure, gas temperature, and rest cavity volume from connected gas_* / pressure
    let p_atm = PneumaticBendingActuator::default().p_atm_pa;
    for gc in &gas_comps {
        if !analysis_map::is_param_driven(p.comp, "p_supply") {
            let p_abs = match gc.kind.as_str() {
                "gas_ambient" => analysis_map::eval_explicit_num(p.project, p.case, gc, "p"),
                "gas_volume" => analysis_map::eval_explicit_num(p.project, p.case, gc, "p0"),
                _ => None,
            };
            if let Some(pa) = p_abs
                && pa > p_atm + 1.0
            {
                p_supply = pa - p_atm;
            }
        }
        if !analysis_map::is_param_driven(p.comp, "temp")
            && let Some(t_g) = analysis_map::eval_comp_temp(p.project, p.case, gc)
        {
            temp_k = t_g;
        }
        if gc.kind == "gas_volume"
            && !analysis_map::is_param_driven(p.comp, "rest_volume")
            && let Some(v) = analysis_map::eval_explicit_num(p.project, p.case, gc, "v")
            && v > 0.0
        {
            rest_volume_m3 = v;
        }
    }
    if gas_comps.is_empty()
        && !analysis_map::is_param_driven(p.comp, "p_supply")
        && let Some(pr) = press_bcs.first()
        && let Some(pg) = analysis_map::eval_explicit_num(p.project, p.case, pr, "p")
        && pg > 0.0
    {
        p_supply = pg;
    }

    let material = if let Some(mu_p) = mu_from_part {
        HyperelasticModel::NeoHookean { mu: mu_p }
    } else if mat_choice.starts_with("Ecoflex") {
        HyperelasticModel::ecoflex_0030()
    } else if mat_choice.starts_with("Custom") {
        HyperelasticModel::NeoHookean { mu: p_num(p, "mu")? }
    } else {
        HyperelasticModel::dragon_skin_10()
    };

    let actuator = PneumaticBendingActuator {
        length_m,
        width_m,
        wall_offset_m: p_num(p, "wall_offset")?,
        wall_thickness_m,
        cavity_area_m2: p_num(p, "cavity_area")?,
        pressure_moment_arm_m: p_num(p, "moment_arm")?,
        base_ei_nm2: p_num(p, "base_ei")?,
        rest_volume_m3,
        material,
        temperature_k: temp_k,
        ..PneumaticBendingActuator::default()
    };

    if mode == PNEU_MODES[0] {
        let cd_a = p_num(p, "orifice_cd_a")?;
        let duration = p_num(p, "duration")?;
        let dt = p_num(p, "dt")?;
        let n_steps = (duration / dt).round().max(1.0) as usize;

        let mut drv = PneumaticCavityDriver::new(actuator);
        let mut times = Vec::with_capacity(n_steps + 1);
        let mut p_g = Vec::with_capacity(n_steps + 1);
        let mut kappas = Vec::with_capacity(n_steps + 1);
        let mut angles = Vec::with_capacity(n_steps + 1);
        let mut vols = Vec::with_capacity(n_steps + 1);
        let mut masses = Vec::with_capacity(n_steps + 1);
        let mut forces = Vec::with_capacity(n_steps + 1);
        let mut max_gas_res = 0.0_f64;

        let record = |s: PneumaticCavityState,
                      r_gas: f64,
                      times: &mut Vec<f64>,
                      p_g: &mut Vec<f64>,
                      kappas: &mut Vec<f64>,
                      angles: &mut Vec<f64>,
                      vols: &mut Vec<f64>,
                      masses: &mut Vec<f64>,
                      forces: &mut Vec<f64>,
                      max_gas_res: &mut f64| {
            times.push(s.time_s);
            p_g.push(s.gauge_pressure_pa);
            kappas.push(s.curvature_inv_m);
            angles.push(s.tip_angle_rad);
            vols.push(s.cavity_volume_m3);
            masses.push(s.gas_mass_kg);
            forces.push(s.blocked_force_n);
            let gas_err = ((s.abs_pressure_pa * s.cavity_volume_m3)
                / (s.gas_mass_kg * r_gas * s.temperature_k).max(1e-30)
                - 1.0)
                .abs();
            if gas_err > *max_gas_res {
                *max_gas_res = gas_err;
            }
        };

        record(
            drv.state,
            drv.actuator.r_gas,
            &mut times,
            &mut p_g,
            &mut kappas,
            &mut angles,
            &mut vols,
            &mut masses,
            &mut forces,
            &mut max_gas_res,
        );
        for k in 0..n_steps {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            let s = drv.step_orifice_supply(p_supply, cd_a, dt)?;
            record(
                s,
                drv.actuator.r_gas,
                &mut times,
                &mut p_g,
                &mut kappas,
                &mut angles,
                &mut vols,
                &mut masses,
                &mut forces,
                &mut max_gas_res,
            );
            progress((k + 1) as f32 / n_steps as f32);
        }

        let end = drv.state;
        push_series(res, comp, "gauge pressure", "Pa", &times, &p_g);
        push_series(res, comp, "curvature", "1/m", &times, &kappas);
        push_series(res, comp, "tip angle", "rad", &times, &angles);
        push_series(res, comp, "cavity volume", "m^3", &times, &vols);
        push_series(res, comp, "gas mass", "kg", &times, &masses);
        push_series(res, comp, "blocked force", "N", &times, &forces);

        push_curve(res, comp, "gauge pressure", "time", "s", "Pa", times.clone(), p_g);
        push_curve(res, comp, "tip angle", "time", "s", "rad", times.clone(), angles);
        push_curve(res, comp, "cavity volume", "time", "s", "m^3", times, vols);

        push_metric(res, comp, "final gauge pressure", end.gauge_pressure_pa, "Pa");
        push_metric(res, comp, "final curvature", end.curvature_inv_m, "1/m");
        push_metric(res, comp, "final tip angle", end.tip_angle_rad, "rad");
        push_metric(res, comp, "final cavity volume", end.cavity_volume_m3, "m^3");
        push_metric(res, comp, "final gas mass", end.gas_mass_kg, "kg");
        push_metric(res, comp, "final blocked force", end.blocked_force_n, "N");
        push_metric(res, comp, "boundary PV work", end.pv_work_j, "J");
        push_metric(res, comp, "ideal gas law residual", max_gas_res, "-");

        log(format!(
            "{comp}: transient pneumatic charging to {p_supply:.0} Pa: P_end = {:.0} Pa, theta_end = {:.2} deg, V = {:.2e} m³, PV/mRT err = {max_gas_res:.2e}",
            end.gauge_pressure_pa,
            end.tip_angle_rad.to_degrees(),
            end.cavity_volume_m3
        ));
    } else {
        let n_pts = p_int(p, "n_points")?.clamp(2, 200) as usize;
        let mut ps = Vec::with_capacity(n_pts);
        let mut kappas = Vec::with_capacity(n_pts);
        let mut angles = Vec::with_capacity(n_pts);
        let mut vols = Vec::with_capacity(n_pts);
        let mut forces = Vec::with_capacity(n_pts);
        let mut last_eq = actuator.solve_equilibrium(0.0)?;
        for i in 0..n_pts {
            let pg = p_supply * (i as f64) / ((n_pts - 1) as f64);
            let eq = actuator.solve_equilibrium(pg)?;
            ps.push(pg);
            kappas.push(eq.curvature_inv_m);
            angles.push(eq.tip_angle_rad);
            vols.push(eq.cavity_volume_m3);
            forces.push(eq.blocked_force_n);
            last_eq = eq;
            progress((i + 1) as f32 / n_pts as f32);
        }

        push_curve(res, comp, "curvature", "gauge pressure", "Pa", "1/m", ps.clone(), kappas);
        push_curve(res, comp, "tip angle", "gauge pressure", "Pa", "rad", ps.clone(), angles);
        push_curve(res, comp, "cavity volume", "gauge pressure", "Pa", "m^3", ps.clone(), vols);
        push_curve(res, comp, "blocked force", "gauge pressure", "Pa", "N", ps, forces);

        push_metric(res, comp, "final gauge pressure", last_eq.gauge_pressure_pa, "Pa");
        push_metric(res, comp, "final curvature", last_eq.curvature_inv_m, "1/m");
        push_metric(res, comp, "final tip angle", last_eq.tip_angle_rad, "rad");
        push_metric(res, comp, "final cavity volume", last_eq.cavity_volume_m3, "m^3");
        push_metric(res, comp, "final gas mass", last_eq.gas_mass_kg, "kg");
        push_metric(res, comp, "final blocked force", last_eq.blocked_force_n, "N");

        push_scalar_channel(res, comp, "final curvature", "1/m", last_eq.curvature_inv_m);
        push_scalar_channel(res, comp, "final tip angle", "rad", last_eq.tip_angle_rad);
        push_scalar_channel(res, comp, "final blocked force", "N", last_eq.blocked_force_n);

        log(format!(
            "{comp}: pressure sweep 0–{p_supply:.0} Pa: kappa = {:.2} 1/m, theta = {:.2} deg, F_blocked = {:.3} N",
            last_eq.curvature_inv_m,
            last_eq.tip_angle_rad.to_degrees(),
            last_eq.blocked_force_n
        ));
    }
    Ok(())
}

fn run_nitinol_stent(
    p: &P<'_>,
    res: &mut CaseResult,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let mut e_austenite = p_num(p, "e_austenite")?;
    let mut nominal_diam = p_num(p, "nominal_diam")?;
    let mut length_m = p_num(p, "length")?;
    let mut temp_k = p_num(p, "temp")?;
    let crimp_d = p_num(p, "crimp_diam")?;

    // Extract stent/vessel geometry & material from connected fe_solid / fe_shell / body on 'part'
    let parts = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["part"],
        &["fe_solid", "fe_shell", "body"],
    );
    if let Some(part) = parts.first() {
        // Multi-feature lattices (e.g. crown-strut stents built from many small cylinders) use the
        // overall bounding envelope rather than the first individual strut cylinder.
        let is_multi_feature = part
            .geom
            .as_ref()
            .and_then(|gr| p.project.geometry(gr.asset_id))
            .is_some_and(|asset| {
                asset
                    .features
                    .iter()
                    .filter(|f| {
                        f.enabled
                            && !matches!(
                                f.op,
                                crate::geom::BoolOpOrMod::Subtract
                                    | crate::geom::BoolOpOrMod::Modify
                            )
                    })
                    .count()
                    > 1
            });
        let cyl_dims = if is_multi_feature {
            analysis_map::part_bbox_dims(p.project, p.case, part).and_then(|[lx, ly, lz]| {
                let mut s = [lx, ly, lz];
                s.sort_by(|a, b| a.total_cmp(b));
                (s[0] > 1e-9 && s[2] > 1e-9).then_some((0.5 * s[0], s[2]))
            })
        } else {
            analysis_map::part_cylinder_dims(p.project, p.case, part)
        };
        if let Some((r_cyl, l_cyl)) = cyl_dims {
            if !analysis_map::is_param_driven(p.comp, "nominal_diam") && 2.0 * r_cyl > crimp_d {
                nominal_diam = 2.0 * r_cyl;
            }
            if !analysis_map::is_param_driven(p.comp, "length") && l_cyl > 1e-6 {
                length_m = l_cyl;
            }
        }
        if !analysis_map::is_param_driven(p.comp, "e_austenite")
            && let Some(e_mod) = analysis_map::eval_part_material(p.project, p.case, part, "E")
            && e_mod > 1.0e9
        {
            e_austenite = e_mod;
        }
    }

    // Extract body/deployment temperature from connected temperature_bc / th_temperature / convection_bc
    if !analysis_map::is_param_driven(p.comp, "temp") {
        let thermal_bcs = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["part", "thermal"],
            &["temperature_bc", "th_temperature", "convection_bc", "th_convection"],
        );
        if let Some(t_val) = thermal_bcs
            .iter()
            .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
        {
            temp_k = t_val;
        }
    }

    let mat = NitinolParams {
        e_a_pa: e_austenite,
        e_m_pa: p_num(p, "e_martensite")?,
        eps_l: p_num(p, "eps_l")?,
        ..NitinolParams::default()
    };
    let stent = NitinolStent {
        material: mat,
        nominal_diameter_m: nominal_diam,
        length_m,
        strut_thickness_m: p_num(p, "strut_thickness")?,
        strut_width_m: p_num(p, "strut_width")?,
        num_crowns: p_int(p, "num_crowns")?.max(3) as usize,
        num_rings: p_int(p, "num_rings")?.max(1) as usize,
        crown_arm_m: p_num(p, "crown_arm")?,
        temp_k,
    };
    let n_steps = p_int(p, "n_steps")?.clamp(12, 200) as usize;

    let (rrf, cof) = stent.evaluate_crimp_and_deploy(crimp_d, n_steps)?;

    let d_rrf: Vec<f64> = rrf.iter().map(|s| s.diameter_m).collect();
    let f_rrf: Vec<f64> = rrf.iter().map(|s| s.total_radial_force_n).collect();
    let d_cof: Vec<f64> = cof.iter().map(|s| s.diameter_m).collect();
    let f_cof: Vec<f64> = cof.iter().map(|s| s.total_radial_force_n).collect();
    let p_cof: Vec<f64> = cof.iter().map(|s| s.radial_pressure_pa).collect();
    let xi_rrf: Vec<f64> = rrf.iter().map(|s| s.martensite_fraction).collect();

    let peak_rrf = f_rrf.iter().copied().fold(0.0_f64, f64::max);
    let peak_strain = rrf.iter().map(|s| s.peak_hinge_strain).fold(0.0_f64, f64::max);
    let peak_xi = xi_rrf.iter().copied().fold(0.0_f64, f64::max);

    let mid = n_steps / 2;
    // rrf runs D_nom -> D_crimp; cof runs D_crimp -> D_nom; so mid diameter matches index mid in both
    let rrf_mid = rrf[mid].total_radial_force_n;
    let cof_mid = cof[mid].total_radial_force_n;
    let hyst_ratio = cof_mid / rrf_mid.max(1e-12);

    let (sig_s_am, _) = mat.forward_thresholds(stent.temp_k);
    let (_, sig_s_ma) = mat.reverse_thresholds(stent.temp_k);
    let (eps_loop, sig_loop, _, w_diss) =
        simulate_uniaxial_cycle(&mat, peak_strain.max(0.04), stent.temp_k, 40);

    push_curve(res, comp, "RRF radial force (crimp)", "diameter", "m", "N", d_rrf.clone(), f_rrf);
    push_curve(res, comp, "COF radial force (deploy)", "diameter", "m", "N", d_cof.clone(), f_cof);
    push_curve(res, comp, "COF radial pressure (deploy)", "diameter", "m", "Pa", d_cof, p_cof);
    push_curve(res, comp, "outer fiber martensite fraction", "diameter", "m", "-", d_rrf, xi_rrf);
    push_curve(res, comp, "uniaxial stress-strain loop", "strain", "-", "Pa", eps_loop, sig_loop);

    push_metric(res, comp, "peak RRF (crimped)", peak_rrf, "N");
    push_metric(res, comp, "RRF at mid-diameter", rrf_mid, "N");
    push_metric(res, comp, "COF at mid-diameter", cof_mid, "N");
    push_metric(res, comp, "hysteresis ratio COF/RRF (mid)", hyst_ratio, "-");
    push_metric(res, comp, "peak hinge strain", peak_strain, "-");
    push_metric(res, comp, "peak martensite fraction", peak_xi, "-");
    push_metric(res, comp, "forward plateau stress", sig_s_am, "Pa");
    push_metric(res, comp, "reverse plateau stress", sig_s_ma, "Pa");
    push_metric(res, comp, "superelastic loop dissipation", w_diss, "J/m^3");

    push_scalar_channel(res, comp, "peak RRF", "N", peak_rrf);
    push_scalar_channel(res, comp, "COF mid-diameter", "N", cof_mid);
    push_scalar_channel(res, comp, "peak martensite fraction", "-", peak_xi);

    log(format!(
        "{comp}: NiTi stent ({:.1} -> {:.1} mm @ {:.1} K): peak RRF = {peak_rrf:.2} N, mid COF/RRF = {cof_mid:.2}/{rrf_mid:.2} N ({hyst_ratio:.2}), xi_max = {peak_xi:.3}",
        stent.nominal_diameter_m * 1e3,
        crimp_d * 1e3,
        stent.temp_k
    ));
    Ok(())
}

/// Runs every `soft_pneumatic_actuator` and `soft_nitinol_stent` component in `project`.
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_soft(&c.kind)).collect();
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let p = P { comp, project, case };
        let mut sub = |f: f32| progress((i as f32 + f.clamp(0.0, 1.0)) / n as f32);
        match comp.kind.as_str() {
            SOFT_PNEUMATIC => run_pneumatic_actuator(&p, res, cancel, &mut sub, log)?,
            SOFT_NITINOL_STENT => run_nitinol_stent(&p, res, log)?,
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
