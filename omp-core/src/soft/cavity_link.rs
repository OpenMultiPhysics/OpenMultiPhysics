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
use crate::comp_def::{Cat, CompDef, Dim, Domain, Physics, Side, interface};
use crate::exec::STOPPED;
use crate::issue::Issue;
use crate::model::{Component, Project, Value};
use crate::params::P;
use crate::result::{ChannelMeta, Curve, CurveDomain};
use crate::run::CaseResult;
use crate::validate::analysis_map;
use std::sync::atomic::{AtomicBool, Ordering};

pub const SOFT_PNEUMATIC: &str = "soft_pneumatic_actuator";
pub const SOFT_NITINOL_STENT: &str = "soft_nitinol_stent";

/// All soft-mechanics / biomedical model-map component kinds.
pub const KINDS: &[&str] = &[SOFT_PNEUMATIC, SOFT_NITINOL_STENT];

pub const PNEU_MODES: &[&str] = &["Transient pneumatic charging", "Pressure sweep (quasi-static)"];
pub const ELASTOMER_PRESETS: &[&str] = &["Dragon Skin 10 (150 kPa)", "Ecoflex 00-30 (45 kPa)", "Custom Neo-Hookean"];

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

/// Per-attribute help overrides for the soft-mechanics domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `soft_pneumatic_actuator` and `soft_nitinol_stent`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if is_soft(kind) { Some(notes(kind)) } else { None }
}

/// Model-reference notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        SOFT_PNEUMATIC => {
            "Coupled compressible pneumatic cavity and hyperelastic elastomeric bending actuator study (PneuNet / fiber-reinforced soft finger).\n\n\
- Coupled gas-structure equilibrium: simultaneously satisfies ideal-gas chamber state $P_{\\text{abs}} V(\\kappa) = m R T$ and hyperelastic Neo-Hookean / Ogden shell follower-pressure bending balance $M_{\\text{el}}(\\kappa) = P_{\\text{gauge}} A_{\\text{cav}} e_{\\text{arm}}$.\n\
- Transient charging: RK2 midpoint integration of choked / subsonic isentropic orifice inflow ($\\gamma = 1.4$) with continuous cavity volume expansion $V(\\kappa)$.\n\
- Outputs: gauge pressure (Pa), curvature (1/m), tip angle (rad), cavity volume (m³), enclosed gas mass (kg), blocked tip force (N), and ideal-gas closure residual.\n\
- Runs on its own (standalone study component; programmatic step coupling via PneumaticCavityDriver)."
        }
        SOFT_NITINOL_STENT => {
            "Superelastic Nitinol (NiTi) shape-memory alloy self-expanding vascular stent radial deployment study.\n\n\
- Constitutive law: 1D Brinson / Auricchio incremental return-mapping superelasticity with Reuss compliance $S(\\xi) = (1 - \\xi)/E_A + \\xi/E_M$ and Clausius–Clapeyron temperature-dependent transformation plateaus.\n\
- Ring-strut mechanics: through-thickness fiber integration over rectangular V-crown hinges during catheter crimping (Radial Resistive Force, RRF) and arterial deployment (Chronic Outward Force, COF).\n\
- Outputs: RRF and COF radial force and radial contact pressure vs diameter, outer-fiber martensite fraction, uniaxial stress-strain hysteresis loop, and superelastic energy dissipation.\n\
- Runs on its own (standalone study component)."
        }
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
        let mass0 = actuator.p_atm_pa * actuator.rest_volume_m3 / (actuator.r_gas * actuator.temperature_k).max(1e-12);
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
            let (p_hi, p_lo, sign) =
                if p_sup_abs >= p_cav_abs { (p_sup_abs, p_cav_abs, 1.0) } else { (p_cav_abs, p_sup_abs, -1.0) };
            let pr = (p_lo / p_hi).clamp(1e-6, 1.0);
            let flux = if pr <= crit {
                p_hi * (gamma / (r * t)).sqrt() * (2.0 / (gamma + 1.0)).powf((gamma + 1.0) / (2.0 * (gamma - 1.0)))
            } else {
                p_hi * (2.0 * gamma / ((gamma - 1.0) * r * t) * (pr.powf(2.0 / gamma) - pr.powf((gamma + 1.0) / gamma)))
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

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `soft_pneumatic_actuator`.
    pub struct SoftPneumaticParams {
        mode: choice("Analysis mode", "Study", PNEU_MODES, PNEU_MODES[0])
            .help("Transient pneumatic charging integrates compressible orifice inflow over time; Pressure sweep solves quasi-static bending equilibrium from 0 to p_supply."),
        material: choice("Elastomer preset", "Material", ELASTOMER_PRESETS, ELASTOMER_PRESETS[0])
            .help("Hyperelastic elastomer stiffness model for the extensible top wall: Dragon Skin 10 (150 kPa), softer Ecoflex 00-30 (45 kPa), or a custom Neo-Hookean shear modulus."),
        mu: num("Neo-Hookean shear modulus μ", "Material", "Pa", 150_000.0)
            .when("material", &ELASTOMER_PRESETS[2..3])
            .help("Initial shear modulus μ of the incompressible Neo-Hookean elastomer wall (small-strain Young's modulus E ≈ 3μ) [Pa]."),
        length: num("Active bending length L", "Geometry", "m", 0.10)
            .help("Active pressurized bending length L of the soft finger; tip angle scales as θ = κ L [m]."),
        width: num("Cross-section width", "Geometry", "m", 0.020)
            .help("Out-of-plane cross-section width b of the extensible elastomeric wall [m]."),
        wall_offset: num("Top wall neutral-axis offset", "Geometry", "m", 0.008)
            .help("Distance from the strain-limiting bottom neutral axis to the extensible top wall mid-surface [m]."),
        wall_thickness: num("Extensible wall thickness", "Geometry", "m", 0.0025)
            .help("Thickness of the extensible elastomeric top wall that stretches during bending [m]."),
        cavity_area: num("Pressurized cavity area A_cav", "Geometry", "m²", 1.8e-4)
            .help("Internal cross-sectional area of the pressurized air chamber over which gauge pressure generates axial thrust [m²]."),
        moment_arm: num("Pressure moment arm e_arm", "Geometry", "m", 0.0055)
            .help("Centroidal lever arm from the neutral axis to the pressurized cavity, giving bending moment M_p = P_gauge · A_cav · e_arm [m]."),
        base_ei: num("Strain-limiting base rigidity EI", "Geometry", "N·m²", 1.5e-4)
            .help("Flexural rigidity EI of the strain-limiting bottom layer resisting curvature [N·m²]."),
        rest_volume: num("Rest cavity volume V0", "Geometry", "m³", 1.8e-5)
            .help("Internal pneumatic chamber volume at zero gauge pressure and zero curvature [m³]."),
        p_supply: num("Supply / peak gauge pressure", "Pneumatics", "Pa", 40_000.0)
            .help("Supply manifold gauge pressure (Transient charging) or maximum gauge pressure (Pressure sweep) above atmospheric [Pa]."),
        orifice_cd_a: num("Valve conductance Cd·A", "Pneumatics", "m²", 5.0e-8)
            .when("mode", &PNEU_MODES[..1])
            .help("Effective isentropic valve flow area C_d·A controlling choked/subsonic mass inflow rate into the cavity [m²]."),
        temp: num("Gas temperature", "Pneumatics", "K", 293.15)
            .help("Isothermal working gas temperature T used in the ideal-gas state P_abs·V(κ) = m R T and orifice mass flux [K]."),
        duration: num("Charging duration", "Pneumatics", "s", 1.0)
            .when("mode", &PNEU_MODES[..1])
            .help("Total simulated time window for transient pneumatic inflation [s]."),
        dt: num("Time step", "Pneumatics", "s", 0.01)
            .when("mode", &PNEU_MODES[..1])
            .help("Fixed RK2 midpoint time step for transient orifice charging (must not exceed duration) [s]."),
        n_points: int("Pressure sweep points", "Study", 25)
            .when("mode", &PNEU_MODES[1..2])
            .help("Number of uniformly spaced gauge pressure samples from 0 to p_supply in quasi-static sweep mode (at least 2)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `soft_nitinol_stent`.
    pub struct SoftNitinolStentParams {
        nominal_diam: num("Nominal expanded diameter D_nom", "Stent Geometry", "m", 0.008)
            .help("Stress-free fully expanded outer diameter of the self-expanding Nitinol stent [m]."),
        crimp_diam: num("Crimped catheter diameter D_crimp", "Stent Geometry", "m", 0.0025)
            .help("Target minimum diameter to which the stent is radially crimped before unloading/deployment [m]. Must be smaller than D_nom."),
        length: num("Axial stent length L", "Stent Geometry", "m", 0.025)
            .help("Total axial length L of the stent used to convert radial force into radial contact pressure p_r = F_r / (π D L) [m]."),
        strut_thickness: num("Strut thickness", "Stent Geometry", "m", 0.00018)
            .help("Radial wall thickness of the laser-cut rectangular V-crown struts [m]."),
        strut_width: num("Strut width", "Stent Geometry", "m", 0.00014)
            .help("In-plane bending width of the rectangular V-crown struts; directly governs hinge bending strain and radial force [m]."),
        num_crowns: int("V-crowns per ring", "Stent Geometry", 10)
            .help("Number of circumferential V-crown hinge cells around each stent ring (at least 3)."),
        num_rings: int("Axial rings", "Stent Geometry", 6)
            .help("Number of repeated axial crown rings along the stent length (at least 1)."),
        crown_arm: num("Crown hinge arm length", "Stent Geometry", "m", 0.0018)
            .help("Effective lever-arm length of each V-crown strut from the hinge apex to the inflection point [m]."),
        temp: num("Deployment temperature", "Nitinol SMA", "K", 310.15)
            .help("310.15 K (37 °C) body temperature; must exceed A_f (292 K) for full superelastic recovery."),
        e_austenite: num("Austenite modulus E_A", "Nitinol SMA", "Pa", 60.0e9)
            .help("Elastic Young's modulus of the parent austenite phase (typical medical NiTi: 50–80 GPa) [Pa]."),
        e_martensite: num("Martensite modulus E_M", "Nitinol SMA", "Pa", 28.0e9)
            .help("Elastic Young's modulus of stress-induced detwinned martensite (typical NiTi: 25–40 GPa) [Pa]."),
        eps_l: num("Max transformation strain ε_L", "Nitinol SMA", "-", 0.05)
            .help("Maximum recoverable phase-transformation strain along the superelastic plateau (typical NiTi: 0.04–0.07) [-]."),
        n_steps: int("Diameter steps per phase", "Discretization", 30)
            .help("Number of radial diameter increments for crimping (RRF) and for deployment (COF), clamped to [12, 200]."),
    }
}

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
            params: SoftPneumaticParams::param_defs(),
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
            params: SoftNitinolStentParams::param_defs(),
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

fn p_choice(p: &P<'_>, key: &str) -> String {
    if p.comp.params.contains_key(key) {
        return p.choice(key);
    }
    local_default(&p.comp.kind, key).map(|v| v.display()).unwrap_or_default()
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
            out.push(Issue {
                error: false,
                comp: Some(c.id),
                conn: None,
                msg: "soft pneumatic / Nitinol stent analysis component coexists with other physics and will run as a companion standalone analysis (outputs merged into the case result)".into(),
            });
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
    let sp = SoftPneumaticParams::try_read(p)?;
    let mode = sp.mode.as_str();
    let mat_choice = sp.material.as_str();

    // Extract connected elastomeric part (fe_solid / fe_shell / body) and pneumatic supply (gas_*)
    let part_comps =
        analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell", "body"]);
    let gas_comps =
        analysis_map::connected_by_kinds(p.project, p.comp.id, &["gas"], &["gas_ambient", "gas_volume", "gas_source"]);
    let press_bcs = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["pressure"]);

    let mut length_m = sp.length;
    let mut width_m = sp.width;
    let mut wall_thickness_m = sp.wall_thickness;
    let mut rest_volume_m3 = sp.rest_volume;
    let mut temp_k = sp.temp;
    let mut p_supply = sp.p_supply;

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
            && (mat_choice.starts_with("Custom") || !analysis_map::has_non_default_param(p.comp, "material"))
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
        HyperelasticModel::NeoHookean { mu: sp.mu }
    } else {
        HyperelasticModel::dragon_skin_10()
    };

    let actuator = PneumaticBendingActuator {
        length_m,
        width_m,
        wall_offset_m: sp.wall_offset,
        wall_thickness_m,
        cavity_area_m2: sp.cavity_area,
        pressure_moment_arm_m: sp.moment_arm,
        base_ei_nm2: sp.base_ei,
        rest_volume_m3,
        material,
        temperature_k: temp_k,
        ..PneumaticBendingActuator::default()
    };

    if mode == PNEU_MODES[0] {
        let cd_a = sp.orifice_cd_a;
        let duration = sp.duration;
        let dt = sp.dt;
        let n_steps = (duration / dt).round().max(1.0) as usize;

        let wall_offset = actuator.wall_offset_m;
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
            let gas_err =
                ((s.abs_pressure_pa * s.cavity_volume_m3) / (s.gas_mass_kg * r_gas * s.temperature_k).max(1e-30) - 1.0)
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
                return Err(STOPPED.into());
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

        populate_pneumatic_finger_3d(p, res, &part_comps, wall_offset, &times, &kappas);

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
        let n_pts = sp.n_points.clamp(2, 200) as usize;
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

        // Pseudo-time axis of the sweep: the pressure ramp is spread over the study time, so the
        // time slider of the 3D view and the channels walk through the sweep points together.
        let t_end = if p.project.study.t_end > 0.0 { p.project.study.t_end } else { 1.0 };
        let t_sweep: Vec<f64> = (0..n_pts).map(|i| t_end * i as f64 / (n_pts - 1) as f64).collect();
        push_series(res, comp, "gauge pressure", "Pa", &t_sweep, &ps);
        push_series(res, comp, "curvature", "1/m", &t_sweep, &kappas);
        push_series(res, comp, "tip angle", "rad", &t_sweep, &angles);
        populate_pneumatic_finger_3d(p, res, &part_comps, actuator.wall_offset_m, &t_sweep, &kappas);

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

/// Constant-curvature bending map of a straight, inextensible-neutral-axis finger in its bending plane.
///
/// A material point at arc position `s` [m] from the clamped end along the neutral axis, and at
/// offset `h` [m] from the neutral axis towards the centre of curvature (the strain-limiting side),
/// moves on the arc of radius `1/kappa` to
/// `x = sin(k s)/k - h sin(k s)`, `n = (1 - cos(k s))/k + h cos(k s)`,
/// where `x` runs along the initial length direction and `n` along the initial offset direction
/// (positive towards the centre of curvature). The neutral axis keeps its length, the tip tangent
/// turns by `k s` and the axial strain of a fibre is `-k h` (tension positive; the extensible side,
/// `h < 0`, is stretched). For `|kappa|` near zero the map is the identity.
pub fn constant_curvature_map(kappa: f64, s: f64, h: f64) -> (f64, f64) {
    if kappa.abs() < 1e-12 {
        return (s, h);
    }
    let th = kappa * s;
    let (sn, cs) = th.sin_cos();
    let half = (0.5 * th).sin();
    (sn / kappa - h * sn, 2.0 * half * half / kappa + h * cs)
}

/// Axes and clamp of a finger-like surface mesh for [`constant_curvature_map`].
#[derive(Clone, Copy, Debug)]
struct FingerFrame {
    /// axis of the length (longest bounding-box span)
    ax_s: usize,
    /// axis of the offset from the neutral axis, in the bending plane (shortest span)
    ax_n: usize,
    /// clamped-end coordinate along `ax_s` [m]
    s0: f64,
    /// +1 when the free end lies towards +`ax_s` of the clamp, -1 otherwise
    dir_s: f64,
    /// coordinate of the neutral axis along `ax_n` [m]
    n0: f64,
    /// +1 when the centre of curvature lies towards +`ax_n` of the neutral axis, -1 otherwise
    dir_n: f64,
}

impl FingerFrame {
    /// Finds the length axis, the bending plane, the clamped end and the bending side of a finger mesh.
    ///
    /// * The longest bounding-box span is the length axis, the shortest the offset axis in the bending plane
    ///   (the middle one is the width and stays unchanged).
    /// * The clamped end is the end of the length axis nearest to `clamp_hint` (a point of the mount
    ///   interface of the part), else the low end.
    /// * The pressurised, extensible side is the side of the bounding-box mid-plane towards which the
    ///   surface area is concentrated (ribbed chambers on a flat strain-limiting layer); the finger
    ///   bends towards the opposite side. The neutral axis lies `wall_offset` [m] below the extensible
    ///   end (limited to the mid-plane).
    fn new(verts: &[[f64; 3]], tris: &[[u32; 3]], clamp_hint: Option<[f64; 3]>, wall_offset: f64) -> Option<Self> {
        if verts.is_empty() {
            return None;
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for v in verts {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        let spans = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let mut order = [0usize, 1, 2];
        order.sort_by(|a, b| spans[*b].total_cmp(&spans[*a]));
        let (ax_s, ax_n) = (order[0], order[2]);
        if !(spans[ax_s] > 1e-9) || !(spans[ax_n] > 1e-9) {
            return None;
        }

        let (s0, dir_s) = match clamp_hint {
            Some(h) if (h[ax_s] - lo[ax_s]) > (hi[ax_s] - h[ax_s]) => (hi[ax_s], -1.0),
            _ => (lo[ax_s], 1.0),
        };

        let mid_n = 0.5 * (lo[ax_n] + hi[ax_n]);
        let (mut area_sum, mut moment) = (0.0_f64, 0.0_f64);
        for t in tris {
            let (Some(a), Some(b), Some(c)) =
                (verts.get(t[0] as usize), verts.get(t[1] as usize), verts.get(t[2] as usize))
            else {
                continue;
            };
            let (u, w) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
            let cr = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
            let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            area_sum += area;
            moment += area * ((a[ax_n] + b[ax_n] + c[ax_n]) / 3.0 - mid_n);
        }
        let offset = if area_sum > 0.0 { moment / area_sum } else { 0.0 };
        // sign of the extensible side along ax_n (a tie keeps +ax_n extensible)
        let ext = if offset < -1e-6 * spans[ax_n] { -1.0 } else { 1.0 };
        let ext_end = if ext > 0.0 { hi[ax_n] } else { lo[ax_n] };
        let n0 = ext_end - ext * wall_offset.clamp(0.0, 0.5 * spans[ax_n]);
        Some(FingerFrame { ax_s, ax_n, s0, dir_s, n0, dir_n: -ext })
    }

    /// Arc position `s` [m] from the clamp and offset `h` [m] towards the centre of curvature of a vertex.
    fn arc_offset(&self, v: &[f64; 3]) -> (f64, f64) {
        ((v[self.ax_s] - self.s0) * self.dir_s, (v[self.ax_n] - self.n0) * self.dir_n)
    }

    /// Bent position of vertex `v` for curvature `kappa` [1/m]; the width coordinate is unchanged.
    fn bend(&self, v: &[f64; 3], kappa: f64) -> [f64; 3] {
        let (s, h) = self.arc_offset(v);
        let (x, n) = constant_curvature_map(kappa, s, h);
        let mut out = *v;
        out[self.ax_s] = self.s0 + self.dir_s * x;
        out[self.ax_n] = self.n0 + self.dir_n * n;
        out
    }
}

/// Point of the interface of `part` that is wired to something other than `act_id` (its mount), taken
/// from the geometry interface of the same name; the clamped end of the finger is the one nearest to it.
fn part_mount_point(project: &Project, part: &Component, act_id: u32) -> Option<[f64; 3]> {
    use crate::geom::GeomSelector;
    let asset = part.geom.as_ref().and_then(|gr| project.geometry(gr.asset_id))?;
    project.connections.iter().find_map(|con| {
        let (mine, other) = if con.a.comp == part.id {
            (&con.a, &con.b)
        } else if con.b.comp == part.id {
            (&con.b, &con.a)
        } else {
            return None;
        };
        if other.comp == act_id {
            return None;
        }
        let def = asset.interfaces.iter().find(|i| i.name == mine.interface)?;
        def.selectors.iter().find_map(|s| match s {
            GeomSelector::Plane { point, .. } | GeomSelector::Nearest { point } => Some(*point),
            GeomSelector::Box { min, max } => {
                Some([0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]), 0.5 * (min[2] + max[2])])
            }
            GeomSelector::Sphere { center, .. } => Some(*center),
            _ => None,
        })
    })
}

/// Builds the bending frames of the wired FE part of a `soft_pneumatic_actuator`: the surface mesh of
/// the part is deformed by the constant-curvature map [`constant_curvature_map`] with the curvature
/// `kappa(t)` [1/m] of the analysis (transient charging: one frame per output time; pressure sweep:
/// one per sweep point on its pseudo-time axis `t`), coloured per vertex by the bending strain
/// `-kappa h` [-] (tension positive) and per triangle by the linear-elastic estimate `E |eps|` [Pa] of the
/// axial bending stress when the part carries a Young's modulus. Only done when the run has no other
/// 3D visuals and the part has a geometry.
fn populate_pneumatic_finger_3d(
    p: &P<'_>,
    res: &mut CaseResult,
    parts: &[&Component],
    wall_offset_m: f64,
    t: &[f64],
    kappa: &[f64],
) {
    use crate::assemble::{NodeSrc, Visual};
    use crate::result::Snapshot;
    use std::sync::Arc;

    if !res.visuals.is_empty() || t.len() < 2 || t.len() != kappa.len() {
        return;
    }
    let Some(part) = parts.first() else { return };
    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
    let Some(prev) = part
        .geom
        .as_ref()
        .and_then(|gr| p.project.geometry(gr.asset_id))
        .and_then(|asset| crate::geom::eval::eval_preview(asset, &env, Some(&p.project.geometries)).ok())
        .filter(|m| !m.verts.is_empty() && !m.tris.is_empty())
    else {
        return;
    };
    let clamp = part_mount_point(p.project, part, p.comp.id);
    let Some(fr) = FingerFrame::new(&prev.verts, &prev.tris, clamp, wall_offset_m) else { return };
    let young = analysis_map::eval_part_material(p.project, p.case, part, "E").filter(|e| *e > 0.0);

    let color = part
        .material
        .as_deref()
        .and_then(|mid| {
            p.project
                .materials
                .iter()
                .find(|m| m.id == mid)
                .cloned()
                .or_else(|| crate::materials::find_builtin_material(mid))
        })
        .map_or([232, 176, 120], |m| [m.color[0], m.color[1], m.color[2]]);

    let verts = prev.verts;
    let tris = Arc::new(prev.tris);
    let arc: Vec<(f64, f64)> = verts.iter().map(|v| fr.arc_offset(v)).collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for v in &verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    let length = (hi[fr.ax_s] - lo[fr.ax_s]).abs();
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    // the bent finger stays within its own length of the clamp, so the straight bounding box bounds the scene
    res.size = diag.max(length).max(1e-3);

    let n_nodes = verts.len();
    let n_tris = tris.len();
    let tri_elem: Vec<u32> = (0..n_tris as u32).collect();
    res.visuals.push(Visual::Mesh {
        comp: part.id,
        src: NodeSrc::Global,
        nodes: Arc::new((0..n_nodes as i32).collect()),
        tris: tris.clone(),
        tri_elem: Arc::new(tri_elem),
        lines: Arc::new(Vec::new()),
        color,
        name: part.name.clone(),
        stress: young.map(|_| 0),
        scalar: true,
        efield: None,
        line_radius: 0.0,
    });
    res.field_name = "Bending strain ε = −κ·h (-)".into();

    let n = t.len();
    let stride = ((n - 1) / 100).max(1);
    for i in (0..n).filter(|i| i % stride == 0 || *i == n - 1) {
        let k = kappa[i];
        let nodes: Vec<[f32; 3]> = verts
            .iter()
            .map(|v| {
                let q = fr.bend(v, k);
                [q[0] as f32, q[1] as f32, q[2] as f32]
            })
            .collect();
        let eps: Vec<f64> = arc.iter().map(|&(_, h)| -k * h).collect();
        let stress = match young {
            Some(e) => vec![
                tris.iter()
                    .map(|tr| {
                        let m =
                            (eps[tr[0] as usize].abs() + eps[tr[1] as usize].abs() + eps[tr[2] as usize].abs()) / 3.0;
                        (e * m) as f32
                    })
                    .collect::<Vec<f32>>(),
            ],
            None => Vec::new(),
        };
        res.frames.push(Snapshot {
            t: t[i],
            nodes,
            field: eps.iter().map(|&e| e as f32).collect(),
            stress,
            ..Default::default()
        });
    }
}

fn run_nitinol_stent(p: &P<'_>, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let sp = SoftNitinolStentParams::try_read(p)?;
    let mut e_austenite = sp.e_austenite;
    let mut nominal_diam = sp.nominal_diam;
    let mut length_m = sp.length;
    let mut temp_k = sp.temp;
    let crimp_d = sp.crimp_diam;

    // Extract stent/vessel geometry & material from connected fe_solid / fe_shell / body on 'part'
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell", "body"]);
    if let Some(part) = parts.first() {
        // Multi-feature lattices (e.g. crown-strut stents built from many small cylinders) use the
        // overall bounding envelope rather than the first individual strut cylinder.
        let is_multi_feature = part.geom.as_ref().and_then(|gr| p.project.geometry(gr.asset_id)).is_some_and(|asset| {
            asset
                .features
                .iter()
                .filter(|f| {
                    f.enabled && !matches!(f.op, crate::geom::BoolOpOrMod::Subtract | crate::geom::BoolOpOrMod::Modify)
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
        if let Some(t_val) = thermal_bcs.iter().find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c)) {
            temp_k = t_val;
        }
    }

    let mat =
        NitinolParams { e_a_pa: e_austenite, e_m_pa: sp.e_martensite, eps_l: sp.eps_l, ..NitinolParams::default() };
    let stent = NitinolStent {
        material: mat,
        nominal_diameter_m: nominal_diam,
        length_m,
        strut_thickness_m: sp.strut_thickness,
        strut_width_m: sp.strut_width,
        num_crowns: sp.num_crowns.max(3) as usize,
        num_rings: sp.num_rings.max(1) as usize,
        crown_arm_m: sp.crown_arm,
        temp_k,
    };
    let n_steps = sp.n_steps.clamp(12, 200) as usize;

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
    let (eps_loop, sig_loop, _, w_diss) = simulate_uniaxial_cycle(&mat, peak_strain.max(0.04), stent.temp_k, 40);

    push_curve(res, comp, "RRF radial force (crimp)", "diameter", "m", "N", d_rrf.clone(), f_rrf.clone());
    push_curve(res, comp, "COF radial force (deploy)", "diameter", "m", "N", d_cof.clone(), f_cof.clone());
    push_curve(res, comp, "COF radial pressure (deploy)", "diameter", "m", "Pa", d_cof, p_cof.clone());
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

    // Populate 3D crimping (t in [0, 1] s: D_nom -> D_crimp) and arterial self-expansion
    // deployment (t in (1, 2] s: D_crimp -> D_nom) visual snapshots, von Mises stress, and
    // martensite volume fraction field so 3D geometry & mechanical deformation are viewable in 3D view.
    populate_nitinol_stent_3d(p, res, comp, &parts, &stent, &rrf, &cof);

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

/// Builds 3D deformed FE mesh visual snapshots (plus any surrounding rigid vessel bodies such as
/// `ArterialVessel`) across the radial crimping (`t = 0..1 s`) and arterial deployment (`t = 1..2 s`)
/// cycle of [`run_nitinol_stent`], coloring crown hinges by von Mises stress [Pa] and martensite
/// volume fraction $\xi \in [0, 1]$.
fn populate_nitinol_stent_3d(
    p: &P<'_>,
    res: &mut CaseResult,
    comp: &str,
    parts: &[&Component],
    stent: &NitinolStent,
    rrf: &[super::nitinol::StentForceSample],
    cof: &[super::nitinol::StentForceSample],
) {
    use crate::assemble::{NodeSrc, TriSurf, Visual};
    use crate::result::Snapshot;
    use std::sync::Arc;

    if !res.visuals.is_empty() || rrf.len() < 2 || cof.len() < 2 {
        return;
    }
    let env = crate::geom::eval::case_env(&p.project.cases, p.case);

    let comp_rgb = |c: &Component, fallback: [u8; 3]| -> [u8; 3] {
        if let Some(mid) = c.material.as_deref() {
            if let Some(m) = p
                .project
                .materials
                .iter()
                .find(|m| m.id == mid)
                .cloned()
                .or_else(|| crate::materials::find_builtin_material(mid))
            {
                return [m.color[0], m.color[1], m.color[2]];
            }
        }
        fallback
    };

    // 1. Extract 3D surface mesh of the wired stent part (or synthesize a 3D crown-strut lattice fallback).
    let (stent_comp_id, stent_vis_name, stent_color, base_verts, base_tris) = if let Some(part) = parts.first()
        && let Some(gr) = &part.geom
        && let Some(asset) = p.project.geometry(gr.asset_id)
        && let Ok(prev) = crate::geom::eval::eval_preview(asset, &env, Some(&p.project.geometries))
        && !prev.verts.is_empty()
        && !prev.tris.is_empty()
    {
        (
            part.id,
            part.name.clone(),
            comp_rgb(part, [195, 206, 218]),
            prev.verts,
            prev.tris,
        )
    } else {
        let (v, t) = laser_cut_stent_mesh(
            stent.nominal_diameter_m,
            stent.length_m,
            stent.strut_thickness_m,
            stent.strut_width_m,
            stent.num_rings,
            stent.num_crowns,
        );
        (
            p.comp.id,
            p.comp.name.clone(),
            comp_rgb(p.comp, [195, 206, 218]),
            v,
            t,
        )
    };

    // Determine stent longitudinal axis (longest bbox span, z by default) and center.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &base_verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    let spans = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let ax_z = if spans[2] >= spans[0] && spans[2] >= spans[1] {
        2
    } else if spans[0] >= spans[1] {
        0
    } else {
        1
    };
    let ax_u = (ax_z + 1) % 3;
    let ax_v = (ax_z + 2) % 3;
    let ctr = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];

    // Precompute per-vertex crown-hinge strain weighting: bending curvature and stress-induced
    // martensite transformation peak at the rounded U-crown apices of each serpentine ring, while
    // straight mid-strut inflection zones remain primarily elastic.
    let n_rings_usize = stent.num_rings.max(1);
    let ring_pitch = stent.length_m.max(1e-3) / n_rings_usize as f64;
    let ring_amp = (0.42 * ring_pitch).max(1e-4);
    let vert_hinge_w: Vec<f64> = base_verts
        .iter()
        .map(|v| {
            let z_rel = v[ax_z] - ctr[ax_z];
            // Distance to the nearest serpentine ring mid-strut inflection plane z_c(ri).
            let mut min_dz = f64::INFINITY;
            for ri in 0..n_rings_usize {
                let zc = -0.5 * stent.length_m + (ri as f64 + 0.5) * ring_pitch;
                min_dz = min_dz.min((z_rel - zc).abs());
            }
            let apex = (min_dz / ring_amp).clamp(0.0, 1.0);
            0.18 + 0.82 * apex * apex
        })
        .collect();
    let tri_hinge_w: Vec<f64> = base_tris
        .iter()
        .map(|t| {
            (vert_hinge_w[t[0] as usize] + vert_hinge_w[t[1] as usize] + vert_hinge_w[t[2] as usize]) / 3.0
        })
        .collect();

    let n_nodes = base_verts.len();
    let n_tris = base_tris.len();
    let nodes_idx: Vec<i32> = (0..n_nodes as i32).collect();
    let tri_elem: Vec<u32> = (0..n_tris as u32).collect();

    res.visuals.push(Visual::Mesh {
        comp: stent_comp_id,
        src: NodeSrc::Global,
        nodes: Arc::new(nodes_idx),
        tris: Arc::new(base_tris),
        tri_elem: Arc::new(tri_elem),
        lines: Arc::new(Vec::new()),
        color: stent_color,
        name: stent_vis_name,
        stress: Some(0),
        scalar: true,
        efield: None,
        line_radius: 0.0,
    });
    res.field_name = "Martensite fraction ξ (-)".into();

    // 2. Include surrounding 3D rigid bodies with GeometryAssets on the map (e.g. ArterialVessel).
    let mut body_poses: Vec<[f64; 7]> = Vec::new();
    for c in &p.project.components {
        if c.id == stent_comp_id || c.kind != "body" {
            continue;
        }
        let Some(gr) = &c.geom else { continue };
        let Some(asset) = p.project.geometry(gr.asset_id) else { continue };
        let Ok(prev) = crate::geom::eval::eval_preview(asset, &env, Some(&p.project.geometries)) else {
            continue;
        };
        if prev.verts.is_empty() || prev.tris.is_empty() {
            continue;
        }
        for v in &prev.verts {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        let qc = P { comp: c, project: p.project, case: p.case };
        let pos = qc.vec3("pos").unwrap_or([0.0; 3]);
        let surf = TriSurf {
            verts: prev.verts.iter().map(|v| [v[0] as f32, v[1] as f32, v[2] as f32]).collect(),
            tris: prev.tris,
        };
        let bid = body_poses.len() as i32;
        body_poses.push([pos[0], pos[1], pos[2], 1.0, 0.0, 0.0, 0.0]);
        res.visuals.push(Visual::Body {
            id: bid,
            comp: c.id,
            shape: 4,
            dims: [0.0; 3],
            offset: [0.0; 3],
            color: comp_rgb(c, [214, 92, 98]),
            name: c.name.clone(),
            surf: Some(Arc::new(surf)),
        });
    }

    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    res.size = diag.max(stent.length_m).max(1e-3);

    // 3. Subsample crimping (0..=1 s) + self-expansion deployment (1..=2 s) to ~41 smooth frames.
    let stride = ((rrf.len() - 1) / 20).max(1);
    let mut cycle: Vec<(f64, super::nitinol::StentForceSample)> = Vec::new();
    let n_rrf = rrf.len() - 1;
    for (i, &s) in rrf.iter().enumerate() {
        if i % stride == 0 || i == n_rrf {
            cycle.push((i as f64 / n_rrf as f64, s));
        }
    }
    let n_cof = cof.len() - 1;
    for (i, &s) in cof.iter().enumerate().skip(1) {
        if i % stride == 0 || i == n_cof {
            cycle.push((1.0 + i as f64 / n_cof as f64, s));
        }
    }

    let mut times = Vec::with_capacity(cycle.len());
    let mut d_hist = Vec::with_capacity(cycle.len());
    let mut f_hist = Vec::with_capacity(cycle.len());
    let mut p_hist = Vec::with_capacity(cycle.len());
    let mut xi_hist = Vec::with_capacity(cycle.len());

    let d_nom = stent.nominal_diameter_m.max(1e-6);
    let r_nom = 0.5 * d_nom;
    let t_wall_max = (2.5 * stent.strut_thickness_m).max(4e-4);
    // Precompute initial cylindrical radius & radial wall depth δr = R_out,0 - r_0 so struts
    // preserve their physical radial wall thickness during catheter crimping rather than flattening.
    let base_cyl: Vec<(f64, f64, f64)> = base_verts
        .iter()
        .map(|v0| {
            let du = v0[ax_u] - ctr[ax_u];
            let dv = v0[ax_v] - ctr[ax_v];
            let r0 = du.hypot(dv);
            let dr = (r_nom - r0).clamp(0.0, t_wall_max);
            if r0 > 1e-12 {
                (du / r0, dv / r0, dr)
            } else {
                (1.0, 0.0, 0.0)
            }
        })
        .collect();

    for &(t_s, samp) in &cycle {
        let lam_r = (samp.diameter_m / d_nom).clamp(0.15, 1.25);
        let r_out_cur = 0.5 * samp.diameter_m;
        // Serpentine crown struts elongate slightly along the stent axis during radial crimping and foreshorten upon deployment.
        let lam_z = (1.0 + 0.075 * (1.0 - lam_r)).clamp(0.92, 1.12);
        let comp_hinge = stent.material.compliance(samp.martensite_fraction);
        let sig_peak = ((samp.peak_hinge_strain - stent.material.eps_l * samp.martensite_fraction).max(0.0)
            / comp_hinge.max(1e-18))
        .max(0.0);

        let mut nodes = Vec::with_capacity(n_nodes);
        let mut field = Vec::with_capacity(n_nodes);
        for (vi, v0) in base_verts.iter().enumerate() {
            let (cu, sv, dr) = base_cyl[vi];
            let r_cur = (r_out_cur - dr).max(0.25 * r_out_cur);
            let mut p3 = [0.0f32; 3];
            p3[ax_u] = (ctr[ax_u] + r_cur * cu) as f32;
            p3[ax_v] = (ctr[ax_v] + r_cur * sv) as f32;
            p3[ax_z] = (ctr[ax_z] + (v0[ax_z] - ctr[ax_z]) * lam_z) as f32;
            nodes.push(p3);
            field.push((samp.martensite_fraction * vert_hinge_w[vi]).clamp(0.0, 1.0) as f32);
        }
        let vm_elem: Vec<f32> = tri_hinge_w.iter().map(|&w| (sig_peak * w) as f32).collect();

        res.frames.push(Snapshot {
            t: t_s,
            bodies: body_poses.clone(),
            nodes,
            field,
            stress: vec![vm_elem],
            ..Default::default()
        });
        times.push(t_s);
        d_hist.push(samp.diameter_m);
        f_hist.push(samp.total_radial_force_n);
        p_hist.push(samp.radial_pressure_pa);
        xi_hist.push(samp.martensite_fraction);
    }

    push_series(res, comp, "outer diameter", "m", &times, &d_hist);
    push_series(res, comp, "radial force", "N", &times, &f_hist);
    push_series(res, comp, "radial contact pressure", "Pa", &times, &p_hist);
    push_series(res, comp, "outer-fiber martensite fraction", "-", &times, &xi_hist);
}

/// Generates a watertight, outward-oriented 3D surface mesh `(verts, tris)` of an electropolished
/// laser-cut self-expanding Nitinol hypotube vascular stent:
/// - `num_rings` continuous $360^\circ$ serpentine crown rings with `num_crowns` smooth U-bend
///   keyhole hinges and straight inclined laser-cut struts per ring,
/// - beveled rectangular hypotube cross-section flush with outer radius $R_{\text{out}} = D_{\text{nom}}/2$
///   and radial wall thickness `strut_thickness_m`,
/// - staggered S-curved peak-to-valley longitudinal flex-connector bridges across every inter-ring gap,
/// - integrated proximal and distal radiopaque marker tabs at 4 symmetric crown tips on each end.
pub fn laser_cut_stent_mesh(
    nominal_diameter_m: f64,
    length_m: f64,
    strut_thickness_m: f64,
    strut_width_m: f64,
    num_rings: usize,
    num_crowns: usize,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    use std::f64::consts::TAU;

    let r_out = 0.5 * nominal_diameter_m.max(1e-3);
    let t_rad = strut_thickness_m.clamp(8e-5, 0.25 * r_out);
    let w_str = strut_width_m.clamp(8e-5, 0.25 * r_out);
    let r_mid = r_out - 0.5 * t_rad;
    let hr = 0.5 * t_rad;
    let hw = 0.5 * w_str;

    let n_rings = num_rings.clamp(1, 24);
    let n_crowns = num_crowns.clamp(4, 24);
    let l_m = length_m.max(2e-3);
    let pitch = l_m / n_rings as f64;
    let amp = 0.42 * pitch;
    let shape_k = 2.15_f64;
    let shape_norm = shape_k.tanh();

    // Counter-clockwise 8-vertex beveled hypotube strut cross-section in (e_r, e_b).
    let section_profile = |scale_w: f64| -> [[f64; 2]; 8] {
        let sw = hw * scale_w;
        let cr = 0.76 * hr;
        let cw = 0.76 * sw;
        [
            [hr, -cw],
            [hr, cw],
            [cr, sw],
            [-cr, sw],
            [-hr, cw],
            [-hr, -cw],
            [-cr, -sw],
            [cr, -sw],
        ]
    };

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();

    // Sweeps a sequence of cylindrical centerline points `(theta, z, width_scale)` at `r = r_mid`.
    // When `closed` is true, connects the last station seamlessly back to station 0; otherwise caps both ends.
    let mut sweep_cyl_curve = |pts: &[(f64, f64, f64)], closed: bool| {
        let n = pts.len();
        if n < 3 && closed || n < 2 {
            return;
        }
        let pos_of = |(th, z, _): (f64, f64, f64)| -> [f64; 3] { [r_mid * th.cos(), r_mid * th.sin(), z] };
        let base = verts.len() as u32;
        for i in 0..n {
            let (th, z, w_sc) = pts[i];
            let p_cur = pos_of(pts[i]);
            let p_prev = if i > 0 {
                pos_of(pts[i - 1])
            } else if closed {
                pos_of(pts[n - 1])
            } else {
                p_cur
            };
            let p_next = if i + 1 < n {
                pos_of(pts[i + 1])
            } else if closed {
                pos_of(pts[0])
            } else {
                p_cur
            };
            let mut t = [p_next[0] - p_prev[0], p_next[1] - p_prev[1], p_next[2] - p_prev[2]];
            let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt().max(1e-15);
            t = [t[0] / tl, t[1] / tl, t[2] / tl];

            let er = [th.cos(), th.sin(), 0.0];
            // Right-handed triad (er, eb, t): eb = t × er => eb × t = +er (outward!).
            let mut eb = [
                t[1] * er[2] - t[2] * er[1],
                t[2] * er[0] - t[0] * er[2],
                t[0] * er[1] - t[1] * er[0],
            ];
            let bl = (eb[0] * eb[0] + eb[1] * eb[1] + eb[2] * eb[2]).sqrt().max(1e-15);
            eb = [eb[0] / bl, eb[1] / bl, eb[2] / bl];

            let prof = section_profile(w_sc);
            for [ur, vb] in prof {
                verts.push([
                    p_cur[0] + ur * er[0] + vb * eb[0],
                    p_cur[1] + ur * er[1] + vb * eb[1],
                    z + ur * er[2] + vb * eb[2],
                ]);
            }
        }

        let segs = if closed { n } else { n - 1 };
        for i in 0..segs {
            let ni = (i + 1) % n;
            let b0 = base + (i as u32) * 8;
            let b1 = base + (ni as u32) * 8;
            for m in 0..8u32 {
                let m1 = (m + 1) % 8;
                let (i0, i1, j0, j1) = (b0 + m, b0 + m1, b1 + m, b1 + m1);
                tris.push([i0, i1, j1]);
                tris.push([i0, j1, j0]);
            }
        }

        if !closed {
            // Start cap (outward normal -t) and end cap (outward normal +t).
            let b_start = base;
            let b_end = base + ((n - 1) as u32) * 8;
            for m in 1..7u32 {
                tris.push([b_start, b_start + m + 1, b_start + m]);
                tris.push([b_end, b_end + m, b_end + m + 1]);
            }
        }
    };

    // 1. Continuous closed 360° serpentine U-crown rings.
    // Alternating ring phase shifts by half a crown period (π / n_crowns) so distal peaks of ring
    // `ri` face proximal valleys of ring `ri + 1` directly across each inter-ring flex gap.
    let pts_per_crown = 24usize;
    let ring_samples = n_crowns * pts_per_crown;
    for ri in 0..n_rings {
        let zc = -0.5 * l_m + (ri as f64 + 0.5) * pitch;
        let phase = if ri % 2 == 0 { 0.0 } else { std::f64::consts::PI / (n_crowns as f64) };
        let mut ring_pts = Vec::with_capacity(ring_samples);
        for k in 0..ring_samples {
            let th = TAU * (k as f64) / (ring_samples as f64);
            let psi = (n_crowns as f64) * (th - phase);
            let s = (shape_k * psi.sin()).tanh() / shape_norm;
            // Subtle crown-hinge widening (real laser-cut stents slightly widen U-bend apices to cap peak strain).
            let w_sc = 1.0 + 0.14 * s * s;
            ring_pts.push((th, zc + amp * s, w_sc));
        }
        sweep_cyl_curve(&ring_pts, true);
    }

    // 2. Staggered S-curved peak-to-valley longitudinal flex bridges between adjacent rings.
    let n_bridge_pts = 13usize;
    let bridge_overlap = 0.35 * w_str;
    for ri in 0..n_rings.saturating_sub(1) {
        let z_peak = -0.5 * l_m + (ri as f64 + 0.5) * pitch + amp - bridge_overlap;
        let z_valley = -0.5 * l_m + (ri as f64 + 1.5) * pitch - amp + bridge_overlap;
        if z_valley <= z_peak {
            continue;
        }
        // Distal peaks of even `ri` sit at (k + 0.25) * 2π/N_c; odd `ri` sit at (k + 0.75) * 2π/N_c.
        let apex_off = if ri % 2 == 0 { 0.25 } else { 0.75 };
        let s_sign = if ri % 2 == 0 { 1.0 } else { -1.0 };
        let s_jog = 0.15 * (TAU / n_crowns as f64) * s_sign;
        let parity = (ri / 2) % 2;
        for ci in 0..n_crowns {
            // Connect half the crowns per gap (~5 bridges around 360°), clocked across successive gaps.
            if ci % 2 != parity {
                continue;
            }
            let th0 = TAU * (ci as f64 + apex_off) / (n_crowns as f64);
            let mut bpts = Vec::with_capacity(n_bridge_pts);
            for j in 0..n_bridge_pts {
                let u = j as f64 / (n_bridge_pts - 1) as f64;
                // Smooth S-flex curve with zero circumferential slope at both crown junctions.
                let th = th0 + s_jog * (TAU * u).sin() * (std::f64::consts::PI * u).sin();
                let z = z_peak + (z_valley - z_peak) * u;
                bpts.push((th, z, 0.86));
            }
            sweep_cyl_curve(&bpts, false);
        }
    }

    // 3. Integrated proximal & distal radiopaque paddle marker tabs at 4 symmetric crown tips per end.
    let tab_len = (0.14 * pitch).clamp(0.00035, 0.00070);
    let marker_count = 4usize.min(n_crowns);
    for end in 0..2usize {
        let is_distal = end == 1;
        let ri = if is_distal { n_rings - 1 } else { 0 };
        let zc = -0.5 * l_m + (ri as f64 + 0.5) * pitch;
        // Proximal valleys of ring 0 (`phase = 0`): sin(N_c θ) = -1 at (k + 0.75) * 2π/N_c.
        // Distal peaks of ring n_rings - 1: (k + 0.25) if even, (k + 0.75) if odd.
        let tip_off = if !is_distal {
            0.75
        } else if ri % 2 == 0 {
            0.25
        } else {
            0.75
        };
        let z0 = if is_distal { zc + amp - 0.3 * w_str } else { zc - amp + 0.3 * w_str };
        let dz = if is_distal { tab_len } else { -tab_len };
        for mi in 0..marker_count {
            let ci = (mi * n_crowns) / marker_count;
            let th = TAU * (ci as f64 + tip_off) / (n_crowns as f64);
            let mut tpts = Vec::with_capacity(7);
            for j in 0..7usize {
                let u = j as f64 / 6.0;
                // Smooth paddle flare (1.0 -> 1.55 -> 1.15) mimicking laser-cut radiopaque marker eyelets.
                let flare = 1.0 + 0.55 * (std::f64::consts::PI * u).sin();
                tpts.push((th, z0 + dz * u, flare));
            }
            sweep_cyl_curve(&tpts, false);
        }
    }

    (verts, tris)
}

/// Serializes [`laser_cut_stent_mesh`] as compact Wavefront OBJ bytes for embedding in a 3D [`GeometryAsset`].
pub fn laser_cut_stent_obj(
    nominal_diameter_m: f64,
    length_m: f64,
    strut_thickness_m: f64,
    strut_width_m: f64,
    num_rings: usize,
    num_crowns: usize,
) -> Vec<u8> {
    use std::fmt::Write;
    let (verts, tris) = laser_cut_stent_mesh(
        nominal_diameter_m,
        length_m,
        strut_thickness_m,
        strut_width_m,
        num_rings,
        num_crowns,
    );
    let mut s = String::with_capacity(verts.len() * 34 + tris.len() * 22 + 32);
    s.push_str("o nitinol_stent_lattice\n");
    for v in &verts {
        let _ = writeln!(&mut s, "v {:.6} {:.6} {:.6}", v[0], v[1], v[2]);
    }
    for t in &tris {
        let _ = writeln!(&mut s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    s.into_bytes()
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
            return Err(STOPPED.into());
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Straight finger box `L x b x h` (x length, y width, z height) as a 12-triangle surface mesh.
    fn box_mesh(l: f64, b: f64, h: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut v = Vec::new();
        for &x in &[0.0, l] {
            for &y in &[-0.5 * b, 0.5 * b] {
                for &z in &[0.0, h] {
                    v.push([x, y, z]);
                }
            }
        }
        let quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
        let tris = quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
        (v, tris)
    }

    #[test]
    fn constant_curvature_map_tip_and_arc_length() {
        let (kappa, len) = (18.0_f64, 0.10_f64);
        // neutral-axis tip: (sin(kL)/k, (1 - cos(kL))/k)
        let (x, n) = constant_curvature_map(kappa, len, 0.0);
        assert!((x - (kappa * len).sin() / kappa).abs() < 1e-15);
        assert!((n - (1.0 - (kappa * len).cos()) / kappa).abs() < 1e-15);
        // tip angle = kappa L: the offset direction at the tip is rotated by the same angle
        let (x1, n1) = constant_curvature_map(kappa, len, 1e-3);
        let theta = (-(x1 - x)).atan2(n1 - n);
        assert!((theta - kappa * len).abs() < 1e-9, "tip angle {theta} vs {}", kappa * len);
        // the neutral axis keeps its length (polyline of the mapped points)
        let m = 4000;
        let mut arc = 0.0;
        let mut prev = constant_curvature_map(kappa, 0.0, 0.0);
        for i in 1..=m {
            let q = constant_curvature_map(kappa, len * i as f64 / m as f64, 0.0);
            arc += (q.0 - prev.0).hypot(q.1 - prev.1);
            prev = q;
        }
        assert!((arc - len).abs() < 1e-8, "arc length {arc}");
        // straight limit
        assert_eq!(constant_curvature_map(0.0, 0.07, 0.003), (0.07, 0.003));
        // fibre at offset h towards the centre of curvature has the radius 1/k - h, so strain -k h
        let (xh, nh) = constant_curvature_map(kappa, 0.05, 0.004);
        let r = (xh - 0.0).hypot(nh - 1.0 / kappa);
        assert!((r - (1.0 / kappa - 0.004)).abs() < 1e-12);
    }

    #[test]
    fn finger_frame_clamp_side_and_bent_tip() {
        let (v, t) = box_mesh(0.10, 0.02, 0.016);
        // mount interface at x = 0: clamp at the low end, neutral axis at the mid-plane (offset 8 mm of 16 mm)
        let fr = FingerFrame::new(&v, &t, Some([0.0, 0.0, 0.008]), 0.008).expect("frame");
        assert_eq!((fr.ax_s, fr.ax_n), (0, 2));
        assert_eq!((fr.s0, fr.dir_s), (0.0, 1.0));
        assert!((fr.n0 - 0.008).abs() < 1e-15);
        // free end on the neutral axis: (sin(kL)/k, (1 - cos(kL))/k) towards the bending side
        let kappa = 12.0;
        let tip = fr.bend(&[0.10, 0.0, 0.008], kappa);
        assert!((tip[0] - (kappa * 0.10_f64).sin() / kappa).abs() < 1e-12);
        let dn = (1.0 - (kappa * 0.10_f64).cos()) / kappa;
        assert!((tip[2] - (0.008 + fr.dir_n * dn)).abs() < 1e-12);
        assert_eq!(tip[1], 0.0);
        // straight at kappa = 0, and the clamped end does not move
        for q in &v {
            assert_eq!(fr.bend(q, 0.0), *q);
            if q[0] == 0.0 {
                let b = fr.bend(q, kappa);
                assert!((b[0] - q[0]).abs() < 1e-15 && (b[2] - q[2]).abs() < 1e-15);
            }
        }
        // mount at the far end: the clamp moves to x = L and the finger bends back from there
        let fr2 = FingerFrame::new(&v, &t, Some([0.10, 0.0, 0.008]), 0.008).expect("frame");
        assert_eq!((fr2.s0, fr2.dir_s), (0.10, -1.0));
        let tip2 = fr2.bend(&[0.0, 0.0, 0.008], kappa);
        assert!((tip2[0] - (0.10 - (kappa * 0.10_f64).sin() / kappa)).abs() < 1e-12);
    }
}
