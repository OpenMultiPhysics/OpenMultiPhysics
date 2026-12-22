//! Model-map components for electrochemistry, exhaust aftertreatment, and Direct Air Capture:
//!
//! | Kind | Physics core | Outputs |
//! |---|---|---|
//! | `echem_p2d_cell` | Doyle–Fuller–Newman P2D / SPMe Li-ion cell ([`super::p2d`]) | `voltage (V)`, `SOC`, `heat generation (W/m^2)`, `overpotential (V)`, temperature, Li balance |
//! | `echem_fuel_cell` | PEMFC / SOFC / PEMWE stack ([`super::fuel_cell`]) | Polarization `V(j)`, power density `P(j)`, `H2 flow (kg/s)`, efficiency, heat |
//! | `echem_catalyst_brick` | DOC / NH3-SCR monolith + optional wall-flow DPF ([`super::aftertreatment`]) | Inlet `T` light-off sweep: `CO conversion`, `NOx conversion`, `DPF pressure drop (Pa)` |
//! | `echem_dac_sorbent` | Thermal-swing DAC packed-bed column ([`super::dac`]) | `CO2 loading (mol/kg)`, `bed temperature (K)`, `specific thermal energy (GJ/tCO2)` |
//!
//! # Governing equations (SI units)
//!
//! * **Li-ion P2D / SPMe (`echem_p2d_cell`)** — Doyle, Fuller & Newman (1993); Marquis et al. (2019):
//!   Spherical solid diffusion $\partial c_s / \partial t = r^{-2}\partial_r(D_s r^2 \partial_r c_s)$,
//!   electrolyte salt conservation $\varepsilon_e \partial c_e / \partial t = \partial_x(D_e^{\text{eff}}\partial_x c_e) + a_s(1 - t_+^0)j_n$,
//!   Butler–Volmer kinetics, and lumped thermal energy balance $C''_{\text{th}} dT/dt = \dot{q}''_{\text{irrev}} + \dot{q}''_{\text{rev}} - h(T - T_\infty)$.
//!   Applied 1C reference current density scales the usable anode capacity ($\Delta\theta_{\text{nom}} = 0.80$):
//!   $$i_{\text{app}} = C_{\text{rate}} \cdot \frac{0.80\,\varepsilon_{s,n} L_n c_{s,\max,n} F}{3600}\;[\text{A/m}^2].$$
//!   Total cell polarization overpotential during discharge is $\eta_{\text{cell}} = (U_p(\bar{\theta}_p) - U_n(\bar{\theta}_n)) - V_{\text{cell}}$ [V].
//!
//! * **Electrochemical stack (`echem_fuel_cell`)** — Springer et al. (1991); Carmo et al. (2013); O'Hayre et al. (2016):
//!   Reversible Nernst potential $E_{\text{rev}}(T, p)$, Butler–Volmer activation $\eta_{\text{act}}$,
//!   Springer/YSZ ohmic loss $\eta_{\text{ohm}} = j(t_m/\sigma_m + R_c)$, concentration overpotential
//!   $\eta_{\text{conc}} = -(RT/2F)\ln(1 - j/j_{\text{lim}})$, Faraday stoichiometry
//!   $\dot{m}_{\text{H}_2} = \eta_F N_{\text{cells}} I M_{\text{H}_2} / (2F)$, and thermoneutral heat rejection.
//!
//! * **Exhaust aftertreatment (`echem_catalyst_brick`)** — Voltz et al. (1973); Oh & Cavendish (1982);
//!   Nova & Tronconi (2014); Konstandopoulos & Johnson (1989):
//!   1D monolith plug-flow with Langmuir–Hinshelwood CO/HC oxidation (DOC), standard/fast/$\text{NO}_2$
//!   $\text{NH}_3$-SCR with Temkin surface storage, Hagen–Poiseuille channel $\Delta p$, and Darcy wall-flow
//!   DPF wall + soot-cake pressure drop $\Delta p_{\text{DPF}} = \mu v_w(w_w/k_w + w_{\text{cake}}/k_{\text{cake}}) + \Delta p_{\text{ch}}$.
//!
//! * **Direct Air Capture (`echem_dac_sorbent`)** — Glueckauf (1955) LDF; Toth (1971) / Langmuir isotherms:
//!   Implicit finite-volume gas/solid $\text{CO}_2$ balance $\varepsilon \partial c/\partial t + u\,\partial c/\partial x + \rho_b \partial q/\partial t = 0$,
//!   $\partial q/\partial t = k_{\text{LDF}}(q^*(p_{\text{CO}_2}, T) - q)$, exothermic adsorption energy balance,
//!   and thermal-swing specific thermal energy $\text{STE} = Q_{\text{in}} / m_{\text{CO}_2,\text{des}}$ [$\text{GJ}/\text{tCO}_2$].

use super::aftertreatment::{
    CatalystBrick, CatalystKind, DocKinetics, DpfConfig, ExhaustGas, MonolithGeometry, ScrKinetics, WallFlowDpf,
};
use super::dac::{DacBedConfig, DacColumnSolver, IsothermModel, SorbentMaterial};
use super::fuel_cell::{FuelCellChannel1d, FuelCellConfig, FuelCellSolver, FuelCellTech};
use super::p2d::{LiIonCellParams, P2dBatterySolver, P2dResult, SpmeBatterySolver};
use crate::comp_def::{Cat, CompDef, Dim, Domain, Physics, Side, interface};
use crate::exec::STOPPED;
use crate::issue::Issue;
use crate::model::{Component, Project, StudyKind, Value};
use crate::params::P;
use crate::result::{ChannelMeta, Curve, CurveDomain};
use crate::run::CaseResult;
use crate::validate::analysis_map;
use std::sync::atomic::{AtomicBool, Ordering};

pub const P2D_CELL: &str = "echem_p2d_cell";
pub const FUEL_CELL: &str = "echem_fuel_cell";
pub const CATALYST_BRICK: &str = "echem_catalyst_brick";
pub const DAC_SORBENT: &str = "echem_dac_sorbent";

/// All electrochemistry / aftertreatment / DAC model-map component kinds.
pub const KINDS: &[&str] = &[P2D_CELL, FUEL_CELL, CATALYST_BRICK, DAC_SORBENT];

pub const P2D_MODELS: &[&str] = &["P2D (Doyle–Fuller–Newman)", "SPMe (Single-Particle + Electrolyte)"];
pub const P2D_CHEMISTRIES: &[&str] = &["Graphite / NMC", "Graphite / LFP"];
pub const FC_TECHS: &[&str] = &["PEMFC", "SOFC", "PEMWE"];
pub const CAT_MODES: &[&str] = &["DOC (Oxidation)", "NH3-SCR (deNOx)", "DOC + SCR + DPF Train"];
pub const DAC_ISOTHERMS: &[&str] = &["Toth", "Langmuir"];

pub fn is_echem(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_echem(p: &Project) -> bool {
    p.components.iter().any(|c| is_echem(&c.kind))
}

/// Whether `interface` of component `comp_id` has at least one wire on the model map.
pub fn iface_wired(p: &Project, comp_id: u32, iface: &str) -> bool {
    p.connections
        .iter()
        .any(|c| (c.a.comp == comp_id && c.a.interface == iface) || (c.b.comp == comp_id && c.b.interface == iface))
}

/// Whether `c` is a live two-terminal `echem_p2d_cell` coupled into a Transient electrical circuit
/// (both `elec` positive and `n` negative electrical interfaces wired).
pub fn is_live_p2d(p: &Project, c: &Component) -> bool {
    c.kind == P2D_CELL
        && p.study.kind == StudyKind::Transient
        && iface_wired(p, c.id, "elec")
        && iface_wired(p, c.id, "n")
}

/// Whether `c` is a live two-terminal `echem_fuel_cell` coupled into a Transient electrical circuit
/// (both `elec` positive and `n` negative electrical interfaces wired).
pub fn is_live_fuel_cell(p: &Project, c: &Component) -> bool {
    c.kind == FUEL_CELL
        && p.study.kind == StudyKind::Transient
        && iface_wired(p, c.id, "elec")
        && iface_wired(p, c.id, "n")
}

/// Whether `c` is a live flow-through `echem_catalyst_brick` coupled into a Transient gas network
/// (both inlet `gas` and outlet `gas_out` interfaces wired).
pub fn is_live_catalyst(p: &Project, c: &Component) -> bool {
    c.kind == CATALYST_BRICK
        && p.study.kind == StudyKind::Transient
        && iface_wired(p, c.id, "gas")
        && iface_wired(p, c.id, "gas_out")
}

/// Whether `c` participates as a live electrochemical element in the circuit MNA engine.
pub fn is_live_circuit_echem(p: &Project, c: &Component) -> bool {
    is_live_p2d(p, c) || is_live_fuel_cell(p, c)
}

/// Whether `c` participates as a live electrochemical/aftertreatment element in the gas network.
pub fn is_live_gas_echem(p: &Project, c: &Component) -> bool {
    is_live_catalyst(p, c)
        || (is_live_fuel_cell(p, c) && (iface_wired(p, c.id, "gas") || iface_wired(p, c.id, "cathode")))
}

/// Whether `c` runs in live Transient multiphysics co-simulation mode rather than standalone sweep mode.
pub fn is_live_echem(p: &Project, c: &Component) -> bool {
    is_live_p2d(p, c) || is_live_fuel_cell(p, c) || is_live_catalyst(p, c)
}

/// Whether `p` contains any live coupled `echem_*` component.
pub fn has_live_echem(p: &Project) -> bool {
    p.components.iter().any(|c| is_live_echem(p, c))
}

/// Whether the model is driven exclusively by standalone `echem_*` components (unwired or import-only
/// model-map companions, with no live two-way coupled circuit/gas `echem_*` elements).
pub fn echem_only(p: &Project) -> bool {
    !has_live_echem(p) && analysis_map::is_dedicated_family_only(p, is_echem)
}

/// Physics filter classification for library panels.
pub fn physics(kind: &str) -> Vec<Physics> {
    match kind {
        P2D_CELL | FUEL_CELL => vec![Physics::Chemistry, Physics::Electric, Physics::Thermal],
        CATALYST_BRICK | DAC_SORBENT => vec![Physics::Chemistry, Physics::Fluids, Physics::Thermal],
        _ => vec![Physics::Chemistry],
    }
}

/// Model-reference notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        P2D_CELL => {
            "Electrochemical-thermal lithium-ion cell study solving either the full 1D Doyle–Fuller–Newman Pseudo-2D (P2D) model or the Single-Particle Model with Electrolyte (SPMe).\n\n\
- Solid phase: implicit radial spherical diffusion inside representative active particles of both electrodes.\n\
- Electrolyte phase: 1D Bruggeman-scaled salt transport and ionic potential drop across anode, separator, and cathode.\n\
- Thermal balance: irreversible ohmic + reaction overpotential heating plus reversible entropic heat with lumped convective cooling.\n\
- Outputs: time histories and curves for cell voltage (V), SOC (-), heat generation (W/m²), overpotential (V), cell temperature (K), and solid lithium conservation error.\n\
- Runs on its own (standalone study component)."
        }
        FUEL_CELL => {
            "Zero-dimensional polarization and optional 1D along-channel electrochemical stack study for PEMFC, SOFC, and PEM water electrolyzers (PEMWE).\n\n\
- Polarization: reversible Nernst potential $E_{\\text{rev}}(T, p)$, Butler–Volmer activation overpotential, Springer (1991) Nafion or Bossel (1992) YSZ ohmic resistance, and limiting-current concentration polarization.\n\
- Stoichiometry & BoP: Faraday H2/O2/H2O mass flows, thermoneutral heat generation, LHV/HHV stack and net BoP efficiency, and PEMWE specific energy (kWh/kg H2).\n\
- Outputs: polarization curve V(j), power density P(j), H2 flow (kg/s), stack efficiency, and heat generation across j_min..j_max.\n\
- Runs on its own (standalone study component)."
        }
        CATALYST_BRICK => {
            "Exhaust aftertreatment monolith and wall-flow particulate filter study covering Diesel Oxidation Catalysts (DOC), NH3-SCR deNOx bricks, and integrated DOC + SCR + DPF trains.\n\n\
- DOC: Voltz (1973) Langmuir–Hinshelwood CO and hydrocarbon oxidation with washcoat Thiele effectiveness and external film mass transfer.\n\
- NH3-SCR: standard, fast, and NO2-SCR reactions with Temkin NH3 surface adsorption/desorption storage.\n\
- Wall-flow DPF: Konstandopoulos & Johnson (1989) Darcy porous-wall, soot-cake, and channel pressure drop.\n\
- Outputs: inlet-temperature light-off sweep curves for CO conversion, NOx conversion, DPF pressure drop (Pa), and T50 light-off metrics.\n\
- Runs on its own (standalone study component)."
        }
        DAC_SORBENT => {
            "Thermal-Swing Adsorption (TSA) Direct Air Capture packed-bed sorbent column study.\n\n\
- Equilibria: van 't Hoff temperature-dependent Langmuir or Toth (1971) CO2 adsorption isotherms.\n\
- Kinetics & transport: Linear Driving Force (LDF) solid uptake coupled implicitly with 1D axial plug-flow mass and exothermic thermal energy balances.\n\
- Outputs: full adsorption + thermal desorption cycle histories for CO2 loading (mol/kg), bed temperature (K), outlet CO2 (ppm), specific thermal energy (GJ/tCO2), capture fraction, and discrete mass balance error.\n\
- Runs on its own (standalone study component)."
        }
        _ => "",
    }
}

/// Per-attribute help overrides for electrochemistry kinds (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for electrochemistry kinds.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    let n = notes(kind);
    (!n.is_empty()).then_some(n)
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `echem_p2d_cell`.
    pub struct P2dCellParams {
        model: choice("Electrochemical model", "Cell", P2D_MODELS, P2D_MODELS[0])
            .help("Full coupled 1D P2D porous-electrode model or reduced-order SPMe with 1D electrolyte transport."),
        chemistry: choice("Electrode chemistry", "Cell", P2D_CHEMISTRIES, P2D_CHEMISTRIES[0])
            .help("Graphite/NMC (~3.7 V nominal) or Graphite/LFP (~3.25 V flat plateau)."),
        c_rate: num("Discharge C-rate", "Operating", "C", 1.0)
            .help("Applied constant-current discharge C-rate relative to usable anode capacity (0.80 * Q_th / 3600 s)."),
        temp: num("Ambient & initial temperature", "Operating", "K", 298.15)
            .help("Initial uniform cell temperature and ambient cooling sink temperature [K] (overridden by a wired thermal boundary when not parameter-driven)."),
        duration: num("Discharge duration", "Operating", "s", 1800.0)
            .help("Maximum simulated constant-current discharge duration [s]; integration stops earlier if cell voltage reaches v_cutoff."),
        dt: num("Time step", "Operating", "s", 30.0)
            .help("Implicit time-integration step size [s] for coupled solid diffusion, electrolyte transport, and thermal balance (must not exceed duration)."),
        v_cutoff: num("Lower cutoff voltage", "Operating", "V", 2.5)
            .help("Lower terminal voltage threshold [V] at which the constant-current discharge terminates."),
        area: num("Active cell area", "Geometry & Thermal", "m²", 0.10)
            .help("Electrode geometric active area [m²] scaling total cell current and capacity."),
        h_cool: num("Cooling coefficient h", "Geometry & Thermal", "W/(m²·K)", 15.0)
            .help("Lumped surface convective heat transfer coefficient h [W/(m²·K)] rejecting cell heat to the ambient temperature (0 = adiabatic)."),
        r_film: num("Anode SEI film resistance", "Geometry & Thermal", "Ω·m²", 0.0)
            .help("Area-specific anode solid-electrolyte interphase (SEI) ohmic film resistance [Ω·m²] added to the negative electrode overpotential."),
        n_cells_x: int("Axial cells per electrode", "Discretization", 8)
            .help("Number of 1D finite-volume cells across each porous electrode thickness (clamped to 2..64; separator uses max(n_cells_x/2, 2))."),
        n_radial: int("Radial particle shells", "Discretization", 8)
            .help("Number of concentric spherical finite-volume shells resolving solid-phase lithium diffusion inside representative active particles (clamped to 2..32)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `echem_fuel_cell`.
    pub struct FuelCellParams {
        tech: choice("Technology", "Stack", FC_TECHS, FC_TECHS[0])
            .help("PEMFC (low-T Nafion fuel cell), SOFC (high-T YSZ ceramic fuel cell), or PEMWE (water electrolyzer)."),
        n_cells: int("Cells in series", "Stack", 100)
            .help("Number of electrically series-connected cells in the stack (>= 1), multiplying stack voltage, power, heat rejection, and H2 mass flow."),
        active_area: num("Active cell area", "Stack", "m²", 0.03)
            .help("Electrochemically active membrane-electrode area per cell [m²]; total stack current is j * active_area."),
        temp: num("Operating temperature", "Operating", "K", 353.15)
            .help("Typical values: ~353 K (PEMFC), ~1023 K (SOFC), ~343 K (PEMWE)."),
        p_anode: num("Anode pressure", "Operating", "Pa", 200_000.0)
            .help("Absolute gas supply pressure at the anode [Pa], entering the Nernst reversible voltage calculation."),
        p_cathode: num("Cathode pressure", "Operating", "Pa", 200_000.0)
            .help("Absolute gas supply pressure at the cathode [Pa], entering the Nernst reversible voltage and oxygen partial pressure."),
        water_activity: num("Water activity / steam fraction", "Operating", "-", 1.0)
            .help("Membrane water activity a_w in (0, 1] for PEMFC/PEMWE or anode steam mole fraction for SOFC."),
        j_min: num("Sweep start current density", "Polarization Sweep", "A/m²", 100.0)
            .help("Minimum current density [A/m²] of the polarization sweep (non-negative; sets the near-OCV evaluation point)."),
        j_max: num("Sweep end current density", "Polarization Sweep", "A/m²", 15_000.0)
            .help("Maximum current density [A/m²] of the polarization sweep (must exceed j_min and stay strictly below j_lim)."),
        j_lim: num("Limiting current density", "Polarization Sweep", "A/m²", 22_000.0)
            .help("Mass-transport limiting current density j_lim [A/m²] governing the logarithmic concentration overpotential -(RT/2F) * ln(1 - j/j_lim)."),
        n_points: int("Sweep points", "Polarization Sweep", 31)
            .help("Number of evenly spaced current-density evaluation points from j_min to j_max (clamped to 2..500)."),
        bop_parasitic: num("BoP parasitic load fraction", "Operating", "-", 0.08)
            .help("Fraction of gross stack electrical power in [0, 0.95) consumed by balance-of-plant auxiliaries (compressors, pumps, fans) when reporting net BoP efficiency."),
        run_1d_channel: boolean("Evaluate 1D along-channel profile", "Discretization", true)
            .help("Also solves and stores a 12-segment equipotential 1D flow channel spatial profile at mid-sweep current density."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `echem_catalyst_brick`.
    pub struct CatalystBrickParams {
        mode: choice("Aftertreatment configuration", "Configuration", CAT_MODES, CAT_MODES[2])
            .help("Exhaust aftertreatment architecture: single DOC oxidation monolith, single NH3-SCR deNOx monolith, or full series DOC + SCR + DPF train."),
        include_dpf: boolean("Include downstream wall-flow DPF", "Configuration", true)
            .when("mode", &["DOC (Oxidation)", "NH3-SCR (deNOx)"])
            .help("Append a downstream wall-flow Diesel Particulate Filter to compute porous-wall and soot-cake Darcy pressure drop."),
        length: num("Monolith length", "Geometry", "m", 0.15)
            .help("Axial length of each honeycomb catalyst monolith brick [m], determining gas residence time and Hagen-Poiseuille pressure drop."),
        frontal_area: num("Monolith frontal area", "Geometry", "m²", 0.015)
            .help("Total cross-sectional frontal area of the monolith brick [m²], setting channel gas velocity and space velocity."),
        mass_flow: num("Exhaust mass flow rate", "Inlet Stream", "kg/s", 0.08)
            .help("Exhaust gas mass flow rate through the aftertreatment train [kg/s]."),
        t_min: num("Light-off sweep T_min", "Light-Off Sweep", "K", 380.0)
            .help("Lowest inlet exhaust gas temperature [K] in the light-off conversion sweep."),
        t_max: num("Light-off sweep T_max", "Light-Off Sweep", "K", 760.0)
            .help("Highest inlet exhaust gas temperature [K] in the light-off conversion sweep (must exceed t_min)."),
        n_temps: int("Sweep temperature points", "Light-Off Sweep", 20)
            .help("Number of evenly spaced inlet temperatures evaluated between t_min and t_max (clamped to 2..200)."),
        y_co_ppm: num("Inlet CO concentration", "Inlet Stream", "ppm", 1500.0)
            .help("Inlet exhaust carbon monoxide dry mole fraction [ppm] oxidized over the DOC."),
        y_no_ppm: num("Inlet NO concentration", "Inlet Stream", "ppm", 400.0)
            .when("mode", &["NH3-SCR (deNOx)", "DOC + SCR + DPF Train"])
            .help("Inlet exhaust nitric oxide (NO) mole fraction [ppm] entering the SCR catalyst."),
        y_no2_ppm: num("Inlet NO2 concentration", "Inlet Stream", "ppm", 50.0)
            .when("mode", &["NH3-SCR (deNOx)", "DOC + SCR + DPF Train"])
            .help("Inlet exhaust nitrogen dioxide (NO2) mole fraction [ppm]; an equimolar NO/NO2 mix promotes the fast-SCR pathway."),
        y_nh3_ppm: num("Inlet NH3 dosing (SCR)", "Inlet Stream", "ppm", 450.0)
            .when("mode", &["NH3-SCR (deNOx)", "DOC + SCR + DPF Train"])
            .help("Ammonia reductant (NH3) mole fraction [ppm] dosed upstream of the SCR brick (typically matched to total NOx)."),
        initial_soot: num("DPF soot loading", "DPF", "kg", 0.010)
            .when("include_dpf", &["true"])
            .help("Accumulated particulate soot mass [kg] inside the wall-flow DPF channels, setting soot-cake thickness and filtration backpressure."),
        n_cells: int("Axial monolith cells", "Discretization", 12)
            .help("Number of 1D axial plug-flow cells per catalyst monolith brick (clamped to 4..64)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `echem_dac_sorbent`.
    pub struct DacSorbentParams {
        isotherm: choice("Adsorption isotherm", "Sorbent", DAC_ISOTHERMS, DAC_ISOTHERMS[0])
            .help("Toth (1971) heterogeneous solid-amine isotherm or classical Langmuir isotherm."),
        q_max: num("Saturation capacity q_max", "Sorbent", "mol/kg", 3.2)
            .help("Maximum equilibrium CO2 adsorption capacity q_max per unit sorbent mass [mol/kg] (typically 1.5-4.0 mol/kg for solid-amine sorbents)."),
        dh_ads: num("Adsorption enthalpy ΔH_ads", "Sorbent", "J/mol", -62_000.0)
            .help("Negative for exothermic CO2 adsorption."),
        length: num("Bed length", "Bed Geometry", "m", 0.25)
            .help("Axial packed-bed column length along the air flow direction [m]."),
        area: num("Bed cross-section area", "Bed Geometry", "m²", 1.0)
            .help("Frontal cross-sectional area of the sorbent bed [m²], scaling total sorbent mass and CO2 throughput."),
        voidage: num("Bed voidage ε", "Bed Geometry", "-", 0.42)
            .help("Inter-particle gas void fraction epsilon in (0.05, 0.95) [-]; solid volume fraction is (1 - epsilon)."),
        n_cells: int("Axial cells", "Discretization", 20)
            .help("Number of 1D axial finite-volume cells resolving the CO2 concentration and thermal fronts along the bed (clamped to 4..128)."),
        y_co2_ppm: num("Feed air CO2 concentration", "TSA Cycle", "ppm", 420.0)
            .help("Ambient feed-air CO2 mole fraction [ppm] during the adsorption step (~420 ppm for outdoor air)."),
        t_ads: num("Adsorption temperature", "TSA Cycle", "K", 298.15)
            .help("Feed-air and initial bed temperature [K] during the CO2 adsorption phase."),
        t_des: num("Desorption temperature", "TSA Cycle", "K", 373.15)
            .help("Heated regeneration temperature [K] during thermal-swing desorption (must exceed t_ads; typically 353-393 K for amine sorbents)."),
        t_ads_dur: num("Adsorption phase duration", "TSA Cycle", "s", 600.0)
            .help("Duration [s] of the ambient-air CO2 capture adsorption phase."),
        t_des_dur: num("Desorption phase duration", "TSA Cycle", "s", 600.0)
            .help("Duration [s] of the heated sorbent regeneration and CO2 desorption phase."),
        dt: num("Time step", "TSA Cycle", "s", 10.0)
            .help("Implicit finite-volume time step [s] used throughout the adsorption and desorption cycle."),
        u_ads: num("Adsorption superficial velocity", "TSA Cycle", "m/s", 0.25)
            .help("Superficial feed-air velocity [m/s] (volumetric flow divided by bed frontal area) during adsorption."),
        u_purge: num("Desorption purge velocity", "TSA Cycle", "m/s", 0.05)
            .help("Superficial sweep/purge gas velocity [m/s] carrying desorbed CO2 out of the heated bed during regeneration."),
    }
}

/// Library definitions for all four electrochemistry / aftertreatment / DAC components.
pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: P2D_CELL,
            name: "Li-Ion Cell (P2D / SPMe)",
            dim: Dim::D1,
            cat: Cat::Chemistry,
            also: &[Dim::D0],
            icon: "Li+",
            chrono: "Electrochemistry: Doyle–Fuller–Newman P2D / SPMe Li-ion cell solver",
            description: "1D Pseudo-2D (Newman P2D) and Single-Particle Model with Electrolyte (SPMe) lithium-ion cell. Wire both 'elec' (+) and 'n' (-) into a Transient electrical circuit (and optionally 'thermal' to a thermal node) for live two-way electrochemical-circuit-thermal co-simulation, or leave unwired to run a standalone constant-current discharge study.",
            interfaces: vec![
                interface("elec", Domain::Electric, false, Side::Left),
                interface("n", Domain::Electric, false, Side::Right),
                interface("thermal", Domain::Heat, false, Side::Bottom),
            ],
            params: P2dCellParams::param_defs(),
        },
        CompDef {
            kind: FUEL_CELL,
            name: "Fuel Cell / Electrolyzer Stack",
            dim: Dim::D0,
            cat: Cat::Chemistry,
            also: &[Dim::D1],
            icon: "FC",
            chrono: "Electrochemistry: PEMFC / SOFC / PEMWE polarization & BoP solver",
            description: "Electrochemical stack model for PEMFC, SOFC, and PEM water electrolyzers (PEMWE). Wire both 'elec' (+) and 'n' (-) into a Transient electrical circuit, 'gas' (anode/H2) and optional 'cathode' (air/O2) to gas volumes, and 'thermal' to a thermal node for live two-way co-simulation (Faraday gas consumption/production, Nernst pressure/temperature feedback, and waste heat rejection); or leave unwired for a standalone polarization sweep.",
            interfaces: vec![
                interface("elec", Domain::Electric, false, Side::Left),
                interface("n", Domain::Electric, false, Side::Right),
                interface("gas", Domain::Gas, false, Side::Top),
                interface("cathode", Domain::Gas, false, Side::Right),
                interface("thermal", Domain::Heat, false, Side::Bottom),
            ],
            params: FuelCellParams::param_defs(),
        },
        CompDef {
            kind: CATALYST_BRICK,
            name: "Exhaust Catalyst & DPF",
            dim: Dim::D1,
            cat: Cat::Chemistry,
            also: &[Dim::D0],
            icon: "CAT",
            chrono: "Aftertreatment: 1D DOC / NH3-SCR monolith & wall-flow DPF solver",
            description: "Exhaust aftertreatment monolith (DOC Voltz CO/HC oxidation, NH3-SCR deNOx, and optional wall-flow DPF). Wire both 'gas' (inlet) and 'gas_out' (outlet) into a Transient gas network (and optionally 'thermal' to a wall thermal mass) for live transient flow resistance, light-off conversion, exotherm enthalpy, and wall heat exchange; or leave 'gas_out' unwired for a standalone inlet-temperature light-off sweep.",
            interfaces: vec![
                interface("gas", Domain::Gas, false, Side::Left),
                interface("gas_out", Domain::Gas, false, Side::Right),
                interface("thermal", Domain::Heat, false, Side::Bottom),
            ],
            params: CatalystBrickParams::param_defs(),
        },
        CompDef {
            kind: DAC_SORBENT,
            name: "DAC Sorbent Bed (TSA)",
            dim: Dim::D1,
            cat: Cat::Chemistry,
            also: &[Dim::D0],
            icon: "DAC",
            chrono: "Carbon capture: 1D packed-bed LDF thermal-swing adsorption solver",
            description: "Thermal-Swing Adsorption (TSA) Direct Air Capture packed-bed column study using Langmuir or Toth CO2 isotherms and Linear Driving Force (LDF) kinetics. Simulates an adsorption + thermal desorption cycle to compute CO2 loading, bed temperature, outlet breakthrough ppm, specific thermal energy (GJ/tCO2), and discrete mass balance closure. Wire 'gas' to the ambient air supply and 'thermal' to the desorption heat source/sink on the model map (also runs standalone).",
            interfaces: vec![
                interface("gas", Domain::Gas, false, Side::Left),
                interface("thermal", Domain::Heat, false, Side::Bottom),
            ],
            params: DacSorbentParams::param_defs(),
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
        P2D_CELL => {
            warn_unaccepted_imports(
                project,
                c.id,
                "thermal",
                &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
                out,
            );
        }
        FUEL_CELL => {
            warn_unaccepted_imports(
                project,
                c.id,
                "thermal",
                &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
                out,
            );
            warn_unaccepted_imports(project, c.id, "gas", &["gas_ambient", "gas_volume", "gas_source"], out);
        }
        CATALYST_BRICK => {
            warn_unaccepted_imports(project, c.id, "thermal", &["th_temperature", "temperature_bc"], out);
            warn_unaccepted_imports(project, c.id, "gas", &["gas_ambient", "gas_volume", "gas_combustor"], out);
        }
        DAC_SORBENT => {
            warn_unaccepted_imports(
                project,
                c.id,
                "thermal",
                &["th_temperature", "temperature_bc", "th_convection", "convection_bc"],
                out,
            );
            warn_unaccepted_imports(project, c.id, "gas", &["gas_ambient", "gas_volume"], out);
        }
        _ => {}
    }
}

pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_echem(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: u32, msg: String| {
        out.push(Issue { error: true, comp: Some(id), conn: None, msg });
    };
    let any_live = has_live_echem(project);
    if !echem_only(project) && !any_live {
        for c in &comps {
            out.push(Issue {
                error: false,
                comp: Some(c.id),
                conn: None,
                msg: "electrochemistry / aftertreatment / DAC analysis component coexists with other physics and will run as a companion standalone analysis (outputs merged into the case result)".into(),
            });
            warn_component_imports(project, c, out);
        }
        return;
    }

    for c in comps {
        let is_live = is_live_echem(project, c);
        if any_live && !is_live {
            err(
                out,
                c.id,
                format!(
                    "'{}' is in standalone mode alongside live coupled components: wire both electrical terminals ('elec' + 'n') or gas inlet/outlet ('gas' + 'gas_out') for live Transient coupling",
                    c.kind
                ),
            );
            continue;
        }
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
            P2D_CELL => {
                if !is_live {
                    warn_unaccepted_imports(
                        project,
                        c.id,
                        "thermal",
                        &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
                        out,
                    );
                }
                for k in ["c_rate", "temp", "duration", "dt", "v_cutoff", "area"] {
                    check_pos(out, k);
                }
                for k in ["h_cool", "r_film"] {
                    check_nonneg(out, k);
                }
                if !is_live
                    && let (Ok(dt), Ok(dur)) = (p_num(&p, "dt"), p_num(&p, "duration"))
                    && dt > dur
                {
                    err(out, c.id, "time step 'dt' must not exceed 'duration'".into());
                }
                if p_int(&p, "n_cells_x").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_cells_x' must be at least 2".into());
                }
                if p_int(&p, "n_radial").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_radial' must be at least 2".into());
                }
            }
            FUEL_CELL => {
                if !is_live {
                    warn_unaccepted_imports(
                        project,
                        c.id,
                        "thermal",
                        &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
                        out,
                    );
                    warn_unaccepted_imports(project, c.id, "gas", &["gas_ambient", "gas_volume", "gas_source"], out);
                }
                for k in ["active_area", "temp", "p_anode", "p_cathode", "j_lim"] {
                    check_pos(out, k);
                }
                check_nonneg(out, "j_min");
                if p_int(&p, "n_cells").unwrap_or(0) < 1 {
                    err(out, c.id, "'n_cells' must be at least 1".into());
                }
                if p_int(&p, "n_points").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_points' must be at least 2".into());
                }
                if let Ok(aw) = p_num(&p, "water_activity")
                    && !(aw > 0.0 && aw <= 1.0)
                {
                    err(out, c.id, "'water_activity' must lie in (0, 1]".into());
                }
                if let Ok(bop) = p_num(&p, "bop_parasitic")
                    && !(bop >= 0.0 && bop < 0.95)
                {
                    err(out, c.id, "'bop_parasitic' must lie in [0, 0.95)".into());
                }
                if !is_live
                    && let (Ok(j0), Ok(j1), Ok(jl)) = (p_num(&p, "j_min"), p_num(&p, "j_max"), p_num(&p, "j_lim"))
                {
                    if !(j1 > j0) {
                        err(out, c.id, "'j_max' must exceed 'j_min'".into());
                    }
                    if !(j1 < jl) {
                        err(out, c.id, "'j_max' must be strictly below limiting current density 'j_lim'".into());
                    }
                }
            }
            CATALYST_BRICK => {
                if !is_live {
                    warn_unaccepted_imports(project, c.id, "thermal", &["th_temperature", "temperature_bc"], out);
                    warn_unaccepted_imports(project, c.id, "gas", &["gas_ambient", "gas_volume", "gas_combustor"], out);
                }
                for k in ["length", "frontal_area", "mass_flow", "t_min", "t_max"] {
                    check_pos(out, k);
                }
                for k in ["y_co_ppm", "y_no_ppm", "y_no2_ppm", "y_nh3_ppm", "initial_soot"] {
                    check_nonneg(out, k);
                }
                if !is_live
                    && let (Ok(t0), Ok(t1)) = (p_num(&p, "t_min"), p_num(&p, "t_max"))
                    && !(t1 > t0)
                {
                    err(out, c.id, "'t_max' must exceed 't_min'".into());
                }
                if p_int(&p, "n_temps").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_temps' must be at least 2".into());
                }
                if p_int(&p, "n_cells").unwrap_or(0) < 4 {
                    err(out, c.id, "'n_cells' must be at least 4".into());
                }
            }
            DAC_SORBENT => {
                warn_unaccepted_imports(
                    project,
                    c.id,
                    "thermal",
                    &["th_temperature", "temperature_bc", "th_convection", "convection_bc"],
                    out,
                );
                warn_unaccepted_imports(project, c.id, "gas", &["gas_ambient", "gas_volume"], out);
                for k in [
                    "q_max",
                    "length",
                    "area",
                    "y_co2_ppm",
                    "t_ads",
                    "t_des",
                    "t_ads_dur",
                    "t_des_dur",
                    "dt",
                    "u_ads",
                    "u_purge",
                ] {
                    check_pos(out, k);
                }
                if let Ok(dh) = p_num(&p, "dh_ads")
                    && !(dh < 0.0 && dh.is_finite())
                {
                    err(out, c.id, "'dh_ads' must be negative (exothermic adsorption, J/mol)".into());
                }
                if let Ok(eps) = p_num(&p, "voidage")
                    && !(eps > 0.05 && eps < 0.95)
                {
                    err(out, c.id, "'voidage' must lie in (0.05, 0.95)".into());
                }
                if let (Ok(ta), Ok(td)) = (p_num(&p, "t_ads"), p_num(&p, "t_des"))
                    && !(td > ta)
                {
                    err(out, c.id, "desorption temperature 't_des' must exceed adsorption temperature 't_ads'".into());
                }
                if p_int(&p, "n_cells").unwrap_or(0) < 4 {
                    err(out, c.id, "'n_cells' must be at least 4".into());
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
    let data =
        if res.time.len() == t.len() { y.to_vec() } else { res.time.iter().map(|&tt| interp(t, y, tt)).collect() };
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
        domain: CurveDomain::Chemistry,
    });
}

fn interp(t: &[f64], y: &[f64], x: f64) -> f64 {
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

// ------------------------------------------------------------------------------------ component executors

fn run_p2d_cell(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let cp = P2dCellParams::try_read(p)?;
    let is_spme = cp.model.starts_with("SPMe");
    let is_lfp = cp.chemistry.contains("LFP");
    let c_rate = cp.c_rate;
    let mut temp = cp.temp;
    let duration = cp.duration;
    let dt = cp.dt;
    let v_cutoff = cp.v_cutoff;
    let area = cp.area;
    let mut h_cool = cp.h_cool;
    let r_film = cp.r_film;

    // Extract ambient temperature & convective cooling from wired thermal boundary (respecting Value::Param)
    let th_bcs = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["thermal"],
        &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
    );
    for bc in &th_bcs {
        if !analysis_map::is_param_driven(p.comp, "temp")
            && let Some(t_val) = analysis_map::eval_comp_temp(p.project, p.case, bc)
        {
            temp = t_val;
        }
        if matches!(bc.kind.as_str(), "th_convection" | "convection_bc")
            && !analysis_map::is_param_driven(p.comp, "h_cool")
            && let Some(hv) = analysis_map::eval_explicit_num(p.project, p.case, bc, "h")
            && hv >= 0.0
        {
            h_cool = hv;
        }
    }
    let nx = cp.n_cells_x.clamp(2, 64) as usize;
    let nr = cp.n_radial.clamp(2, 32) as usize;

    let mut params = if is_lfp { LiIonCellParams::lfp_graphite() } else { LiIonCellParams::nmc_graphite() };
    params.n_n = nx;
    params.n_s = (nx / 2).max(2);
    params.n_p = nx;
    params.n_r = nr;
    params.area_m2 = area;
    params.h_cool_w_m2_k = h_cool;
    params.t_ambient_k = temp;
    params.r_film_n = r_film;

    // 1C current density scaled to 80% usable anode stoichiometric window
    let i_1c = 0.80 * params.theoretical_anode_c_m2() / 3600.0;
    let i_app = c_rate * i_1c;
    let n_steps = (duration / dt).round().max(1.0) as usize;

    let theta_n0 = params.theta_n0;
    let theta_n_min = 0.05;
    let soc_of = |th_n: f64| ((th_n - theta_n_min) / (theta_n0 - theta_n_min).max(1e-6)).clamp(0.0, 1.0);

    let mut on_step = |k: usize, n: usize| -> Result<(), String> {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        progress((k + 1) as f32 / n.max(1) as f32);
        Ok(())
    };
    let result: P2dResult = if is_spme {
        let mut solver = SpmeBatterySolver::new(params.clone());
        solver.run_constant_current(i_app, dt, n_steps, v_cutoff, &mut on_step)?
    } else {
        let mut solver = P2dBatterySolver::new(params.clone());
        solver.run_constant_current(i_app, dt, n_steps, v_cutoff, &mut on_step)?
    };

    let n_out = result.steps.len();
    let mut times = Vec::with_capacity(n_out);
    let mut voltages = Vec::with_capacity(n_out);
    let mut socs = Vec::with_capacity(n_out);
    let mut soc_pcts = Vec::with_capacity(n_out);
    let mut heats = Vec::with_capacity(n_out);
    let mut heat_rev_w = Vec::with_capacity(n_out);
    let mut heat_irrev_w = Vec::with_capacity(n_out);
    let mut heat_total_w = Vec::with_capacity(n_out);
    let mut theta_n = Vec::with_capacity(n_out);
    let mut theta_p = Vec::with_capacity(n_out);
    let mut elec_inv_mol = Vec::with_capacity(n_out);
    let mut overpots = Vec::with_capacity(n_out);
    let mut temps = Vec::with_capacity(n_out);
    let mut currents = Vec::with_capacity(n_out);
    let mut li_solid_0 = 0.0_f64;
    let mut li_solid_last = 0.0_f64;

    for (k, out) in result.steps.iter().enumerate() {
        if k == 0 {
            li_solid_0 = out.solid_li_mol_m2;
        }
        li_solid_last = out.solid_li_mol_m2;
        let (u_n, _) = params.ocp_anode(out.theta_n_mean);
        let (u_p, _) = params.ocp_cathode(out.theta_p_mean);
        let ocv = u_p - u_n;
        let soc = soc_of(out.theta_n_mean);
        times.push(out.time_s);
        voltages.push(out.voltage_v);
        socs.push(soc);
        soc_pcts.push(100.0 * soc);
        heats.push(out.heat_total_w_m2);
        heat_rev_w.push(out.heat_rev_w_m2 * area);
        heat_irrev_w.push(out.heat_irrev_w_m2 * area);
        heat_total_w.push(out.heat_total_w_m2 * area);
        theta_n.push(out.theta_n_mean);
        theta_p.push(out.theta_p_mean);
        elec_inv_mol.push(out.electrolyte_li_mol_m2 * area);
        overpots.push(ocv - out.voltage_v);
        temps.push(out.temp_k);
        currents.push(out.current_a_m2);
    }

    let charge_ah = result.cumulative_charge_ah(area);
    let energy_wh = result.cumulative_energy_wh(area);
    let q_total_ah = charge_ah.last().copied().unwrap_or(0.0);
    let e_total_wh = energy_wh.last().copied().unwrap_or(0.0);
    let v_init = voltages.first().copied().unwrap_or(f64::NAN);
    let v_final = voltages.last().copied().unwrap_or(f64::NAN);
    let soc_final = socs.last().copied().unwrap_or(f64::NAN);
    let soc_final_pct = 100.0 * soc_final;
    let q_mean = heats.iter().sum::<f64>() / heats.len().max(1) as f64;
    let q_rev_mean_w = heat_rev_w.iter().sum::<f64>() / heat_rev_w.len().max(1) as f64;
    let q_irrev_mean_w = heat_irrev_w.iter().sum::<f64>() / heat_irrev_w.len().max(1) as f64;
    let theta_p_final = theta_p.last().copied().unwrap_or(f64::NAN);
    let elec_inv_final = elec_inv_mol.last().copied().unwrap_or(f64::NAN);
    let eta_peak = overpots.iter().copied().fold(0.0_f64, |a, b| a.max(b.abs()));
    let t_final = temps.last().copied().unwrap_or(temp);
    let li_err = (li_solid_last - li_solid_0).abs() / li_solid_0.max(1e-12);

    push_series(res, comp, "voltage", "V", &times, &voltages);
    // Canonical state of charge in % (0..100 %); "SOC" fraction kept for backward compatibility.
    push_series(res, comp, "state of charge", "%", &times, &soc_pcts);
    push_series(res, comp, "SOC", "-", &times, &socs);
    push_series(res, comp, "heat generation", "W/m^2", &times, &heats);
    push_series(res, comp, "reversible heat", "W", &times, &heat_rev_w);
    push_series(res, comp, "irreversible heat", "W", &times, &heat_irrev_w);
    push_series(res, comp, "total heat", "W", &times, &heat_total_w);
    push_series(res, comp, "anode stoichiometry", "-", &times, &theta_n);
    push_series(res, comp, "cathode stoichiometry", "-", &times, &theta_p);
    push_series(res, comp, "electrolyte inventory", "mol", &times, &elec_inv_mol);
    push_series(res, comp, "charge transferred", "Ah", &times, &charge_ah);
    push_series(res, comp, "electrical energy", "Wh", &times, &energy_wh);
    push_series(res, comp, "overpotential", "V", &times, &overpots);
    push_series(res, comp, "cell temperature", "K", &times, &temps);
    push_series(res, comp, "current density", "A/m^2", &times, &currents);

    push_curve(res, comp, "voltage", "time", "s", "V", times.clone(), voltages.clone());
    push_curve(res, comp, "state of charge", "time", "s", "%", times.clone(), soc_pcts.clone());
    push_curve(res, comp, "SOC", "time", "s", "-", times.clone(), socs.clone());
    push_curve(res, comp, "heat generation", "time", "s", "W/m^2", times.clone(), heats);
    push_curve(res, comp, "reversible heat", "time", "s", "W", times.clone(), heat_rev_w);
    push_curve(res, comp, "irreversible heat", "time", "s", "W", times.clone(), heat_irrev_w);
    push_curve(res, comp, "cathode stoichiometry", "time", "s", "-", times.clone(), theta_p);
    push_curve(res, comp, "electrolyte inventory", "time", "s", "mol", times.clone(), elec_inv_mol);
    push_curve(res, comp, "charge transferred", "time", "s", "Ah", times.clone(), charge_ah);
    push_curve(res, comp, "electrical energy", "time", "s", "Wh", times.clone(), energy_wh);
    push_curve(res, comp, "overpotential", "time", "s", "V", times, overpots);
    push_curve(res, comp, "voltage vs state of charge", "state of charge", "%", "V", soc_pcts, voltages.clone());
    push_curve(res, comp, "voltage vs SOC", "SOC", "-", "V", socs, voltages);
    let x_m = params.x_centers_m();
    if result.final_ce.len() == x_m.len() && !x_m.is_empty() {
        push_curve(res, comp, "electrolyte concentration", "position x", "m", "mol/m³", x_m.clone(), result.final_ce);
    }
    if result.final_phi_e.len() == x_m.len() && !x_m.is_empty() {
        push_curve(res, comp, "electrolyte potential", "position x", "m", "V", x_m, result.final_phi_e);
    }

    push_metric(res, comp, "initial voltage", v_init, "V");
    push_metric(res, comp, "final voltage", v_final, "V");
    push_metric(res, comp, "final state of charge", soc_final_pct, "%");
    push_metric(res, comp, "final SOC", soc_final, "-");
    push_metric(res, comp, "charge transferred", q_total_ah, "Ah");
    push_metric(res, comp, "electrical energy", e_total_wh, "Wh");
    push_metric(res, comp, "mean heat generation", q_mean, "W/m^2");
    push_metric(res, comp, "mean reversible heat", q_rev_mean_w, "W");
    push_metric(res, comp, "mean irreversible heat", q_irrev_mean_w, "W");
    push_metric(res, comp, "final cathode stoichiometry", theta_p_final, "-");
    push_metric(res, comp, "final electrolyte inventory", elec_inv_final, "mol");
    push_metric(res, comp, "peak overpotential", eta_peak, "V");
    push_metric(res, comp, "final temperature", t_final, "K");
    push_metric(res, comp, "applied current density", i_app, "A/m^2");
    push_metric(res, comp, "solid lithium balance error", li_err, "-");

    log(format!(
        "{comp}: {} ({}) @ {c_rate:.2}C ({i_app:.1} A/m²): V = {v_init:.3} -> {v_final:.3} V, SOC_end = {soc_final_pct:.1}% ({soc_final:.3}), Q = {q_total_ah:.3} Ah, E = {e_total_wh:.2} Wh, q_mean = {q_mean:.1} W/m²",
        if is_spme { "SPMe" } else { "P2D" },
        if is_lfp { "LFP" } else { "NMC" },
    ));
    Ok(())
}

fn run_fuel_cell(p: &P<'_>, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let fp = FuelCellParams::try_read(p)?;
    let tech_str = fp.tech;
    let mut cfg = match tech_str.as_str() {
        "SOFC" => FuelCellConfig::sofc_default(),
        "PEMWE" => FuelCellConfig::pemwe_default(),
        _ => FuelCellConfig::pemfc_default(),
    };
    cfg.n_cells = fp.n_cells.max(1) as usize;
    cfg.active_area_m2 = fp.active_area;
    cfg.temp_k = fp.temp;
    cfg.p_anode_pa = fp.p_anode;
    cfg.p_cathode_pa = fp.p_cathode;
    cfg.water_activity = fp.water_activity;
    cfg.j_lim_a_m2 = fp.j_lim;
    cfg.bop_parasitic_frac = fp.bop_parasitic;

    // Extract operating temperature from wired thermal boundary (respecting Value::Param)
    if !analysis_map::is_param_driven(p.comp, "temp") {
        let th_bcs = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["thermal"],
            &["th_temperature", "th_convection", "temperature_bc", "convection_bc"],
        );
        if let Some(tv) = th_bcs.iter().find_map(|bc| analysis_map::eval_comp_temp(p.project, p.case, bc)) {
            cfg.temp_k = tv;
        }
    }

    // Extract anode / cathode supply pressure from wired gas components (respecting Value::Param).
    // Name-matched gas sources take priority; generic wired sources fill any remaining non-param-driven side.
    let gas_bcs =
        analysis_map::connected_by_kinds(p.project, p.comp.id, &["gas"], &["gas_ambient", "gas_volume", "gas_source"]);
    let mut anode_named = false;
    let mut cathode_named = false;
    let mut generic_p: Option<f64> = None;
    for gc in &gas_bcs {
        let p_val = match gc.kind.as_str() {
            "gas_ambient" => analysis_map::eval_fn0(p.project, p.case, gc, "p"),
            "gas_volume" => analysis_map::eval_explicit_num(p.project, p.case, gc, "p0"),
            _ => None,
        };
        if let Some(pa) = p_val
            && pa > 0.0
        {
            let nm = gc.name.to_ascii_lowercase();
            if nm.contains("cathode") || nm.contains("air") || nm.contains("o2") {
                if !analysis_map::is_param_driven(p.comp, "p_cathode") {
                    cfg.p_cathode_pa = pa;
                    cathode_named = true;
                }
            } else if nm.contains("anode") || nm.contains("h2") || nm.contains("fuel") {
                if !analysis_map::is_param_driven(p.comp, "p_anode") {
                    cfg.p_anode_pa = pa;
                    anode_named = true;
                }
            } else if generic_p.is_none() {
                generic_p = Some(pa);
            }
        }
    }
    if let Some(pa) = generic_p {
        if !anode_named && !analysis_map::is_param_driven(p.comp, "p_anode") {
            cfg.p_anode_pa = pa;
        }
        if !cathode_named && !analysis_map::is_param_driven(p.comp, "p_cathode") {
            cfg.p_cathode_pa = pa;
        }
    }

    let j_min = fp.j_min;
    let j_max = fp.j_max;
    let n_pts = fp.n_points.clamp(2, 500) as usize;
    let run_1d = fp.run_1d_channel;

    let js: Vec<f64> = (0..n_pts).map(|i| j_min + (j_max - j_min) * (i as f64) / ((n_pts - 1) as f64)).collect();
    let solver = FuelCellSolver::new(cfg.clone());
    let pts = solver.polarization_curve(&js);

    let v_cells: Vec<f64> = pts.iter().map(|r| r.cell_voltage_v).collect();
    let p_dens: Vec<f64> = pts.iter().map(|r| r.cell_voltage_v * r.current_density_a_m2).collect();
    let mdot_h2: Vec<f64> = pts.iter().map(|r| r.mdot_h2_kg_s).collect();
    let effs: Vec<f64> = pts.iter().map(|r| r.efficiency_stack).collect();
    let heats: Vec<f64> = pts.iter().map(|r| r.heat_gen_w).collect();

    push_curve(res, comp, "cell voltage", "current density", "A/m^2", "V", js.clone(), v_cells.clone());
    push_curve(res, comp, "power density", "current density", "A/m^2", "W/m^2", js.clone(), p_dens.clone());
    push_curve(res, comp, "H2 flow", "current density", "A/m^2", "kg/s", js.clone(), mdot_h2.clone());
    push_curve(res, comp, "stack efficiency", "current density", "A/m^2", "-", js.clone(), effs.clone());
    push_curve(res, comp, "stack heat generation", "current density", "A/m^2", "W", js.clone(), heats);

    if run_1d {
        let ch = FuelCellChannel1d::new(cfg.clone(), 12);
        let j_mid = 0.5 * (j_min + j_max);
        let ch_res = ch.solve_at_mean_current(j_mid);
        push_curve(
            res,
            comp,
            "1D local current density",
            "axial position x/L",
            "-",
            "A/m^2",
            ch_res.x_norm,
            ch_res.local_j_a_m2,
        );
        push_metric(res, comp, "1D equipotential cell voltage", ch_res.cell_voltage_v, "V");
    }

    let e_nernst = solver.nernst_voltage();
    let (sigma_m, _) = solver.electrolyte_conductivity();
    let (peak_idx, peak_p_dens) =
        p_dens.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, 0.0));
    let rated = &pts[pts.len() / 2];

    push_metric(res, comp, "Nernst reversible voltage", e_nernst, "V");
    push_metric(res, comp, "OCV (at j_min)", v_cells[0], "V");
    push_metric(res, comp, "peak power density", peak_p_dens, "W/m^2");
    push_metric(res, comp, "peak stack power", pts[peak_idx].stack_power_w, "W");
    push_metric(res, comp, "rated H2 flow", rated.mdot_h2_kg_s, "kg/s");
    push_metric(res, comp, "rated stack efficiency", rated.efficiency_stack, "-");
    push_metric(res, comp, "rated BoP efficiency", rated.efficiency_bop, "-");
    push_metric(res, comp, "rated heat generation", rated.heat_gen_w, "W");
    push_metric(res, comp, "electrolyte conductivity", sigma_m, "S/m");
    if cfg.tech == FuelCellTech::Pemwe {
        push_metric(res, comp, "specific energy", rated.specific_energy_kwh_kg_h2, "kWh/kg");
    }

    push_scalar_channel(res, comp, "Nernst voltage", "V", e_nernst);
    push_scalar_channel(res, comp, "peak power density", "W/m^2", peak_p_dens);
    push_scalar_channel(res, comp, "rated H2 flow", "kg/s", rated.mdot_h2_kg_s);
    push_scalar_channel(res, comp, "rated efficiency", "-", rated.efficiency_stack);

    log(format!(
        "{comp}: {tech_str} ({} cells, {:.0} K): E_Nernst = {e_nernst:.3} V, peak P'' = {peak_p_dens:.0} W/m², eta_stack(mid) = {:.3}",
        cfg.n_cells, cfg.temp_k, rated.efficiency_stack
    ));
    Ok(())
}

fn find_t50(temps: &[f64], conv: &[f64]) -> Option<f64> {
    for w in 0..temps.len().saturating_sub(1) {
        if conv[w] < 0.5 && conv[w + 1] >= 0.5 {
            let f = (0.5 - conv[w]) / (conv[w + 1] - conv[w]).max(1e-12);
            return Some(temps[w] + f * (temps[w + 1] - temps[w]));
        }
    }
    None
}

fn run_catalyst_brick(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let cp = CatalystBrickParams::try_read(p)?;
    let mode = cp.mode;
    let use_doc = mode.starts_with("DOC");
    let use_scr = mode.contains("SCR");
    let use_dpf = mode.contains("DPF") || cp.include_dpf;

    let geom =
        MonolithGeometry { length_m: cp.length, frontal_area_m2: cp.frontal_area, ..MonolithGeometry::default() };
    let mass_flow = cp.mass_flow;
    let mut t_min = cp.t_min;
    let mut t_max = cp.t_max;

    // Extract sweep bounds from wired gas/thermal boundaries (respecting Value::Param)
    let wired_t_min = (!analysis_map::is_param_driven(p.comp, "t_min"))
        .then(|| {
            analysis_map::connected_by_kinds(
                p.project,
                p.comp.id,
                &["gas"],
                &["gas_ambient", "gas_volume", "gas_combustor"],
            )
            .iter()
            .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
        })
        .flatten();
    let wired_t_max = (!analysis_map::is_param_driven(p.comp, "t_max"))
        .then(|| {
            analysis_map::connected_by_kinds(p.project, p.comp.id, &["thermal"], &["th_temperature", "temperature_bc"])
                .iter()
                .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
        })
        .flatten();
    match (wired_t_min, wired_t_max) {
        (Some(t_g), Some(t_h)) if t_g < t_h => {
            t_min = t_g;
            t_max = t_h;
        }
        (Some(t_g), _) if t_g < t_max => {
            t_min = t_g;
        }
        (_, Some(t_h)) if t_h > t_min => {
            t_max = t_h;
        }
        _ => {}
    }
    let n_temps = cp.n_temps.clamp(2, 200) as usize;
    let y_co = cp.y_co_ppm * 1.0e-6;
    let y_no = cp.y_no_ppm * 1.0e-6;
    let y_no2 = cp.y_no2_ppm * 1.0e-6;
    let y_nh3 = cp.y_nh3_ppm * 1.0e-6;
    let initial_soot = cp.initial_soot;
    let n_cells = cp.n_cells.clamp(4, 64) as usize;

    let mut temps = Vec::with_capacity(n_temps);
    let mut co_conv = Vec::with_capacity(n_temps);
    let mut nox_conv = Vec::with_capacity(n_temps);
    let mut dp_dpf = Vec::with_capacity(n_temps);
    let mut dp_mono = Vec::with_capacity(n_temps);
    let mut t_out = Vec::with_capacity(n_temps);

    let dpf_cfg = DpfConfig::default();
    let mut filt_area = 0.0_f64;
    let mut cake_thk = 0.0_f64;

    for k in 0..n_temps {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        let tk = t_min + (t_max - t_min) * (k as f64) / ((n_temps - 1) as f64);
        let inlet = ExhaustGas {
            mass_flow_kg_s: mass_flow,
            temp_k: tk,
            y_co,
            y_no,
            y_no2,
            y_nh3: if use_doc && use_scr {
                0.0
            } else if use_scr {
                y_nh3
            } else {
                0.0
            },
            ..ExhaustGas::default()
        };

        let mut stream = inlet;
        let mut c_co = 0.0;
        let mut c_nox = 0.0;
        let mut dp_m = 0.0;

        if use_doc {
            let mut doc = CatalystBrick::new(geom.clone(), CatalystKind::Doc(DocKinetics::default()), n_cells, tk);
            let mut last = doc.step(stream, 2.0);
            for _ in 0..14 {
                last = doc.step(stream, 2.0);
            }
            c_co = last.conversion_co;
            dp_m += last.pressure_drop_pa;
            stream = last.outlet;
        }
        if use_scr {
            let mut scr_in = stream;
            scr_in.y_nh3 = y_nh3;
            let mut scr =
                CatalystBrick::new(geom.clone(), CatalystKind::Scr(ScrKinetics::default()), n_cells, scr_in.temp_k);
            let mut last = scr.step(scr_in, 2.0);
            for _ in 0..24 {
                last = scr.step(scr_in, 2.0);
            }
            c_nox = last.conversion_nox;
            dp_m += last.pressure_drop_pa;
            stream = last.outlet;
        }
        let dp_f = if use_dpf {
            let mut dpf = WallFlowDpf::new(dpf_cfg.clone(), initial_soot, stream.temp_k);
            filt_area = dpf.filtration_area();
            cake_thk = dpf.cake_thickness();
            let d_res = dpf.step(stream, 1.0);
            stream = d_res.outlet;
            d_res.dp_total_pa
        } else {
            0.0
        };

        temps.push(tk);
        co_conv.push(c_co);
        nox_conv.push(c_nox);
        dp_dpf.push(dp_f);
        dp_mono.push(dp_m);
        t_out.push(stream.temp_k);
        progress((k + 1) as f32 / n_temps as f32);
    }

    push_curve(res, comp, "CO conversion", "inlet temperature", "K", "-", temps.clone(), co_conv.clone());
    push_curve(res, comp, "NOx conversion", "inlet temperature", "K", "-", temps.clone(), nox_conv.clone());
    push_curve(res, comp, "DPF pressure drop", "inlet temperature", "K", "Pa", temps.clone(), dp_dpf.clone());
    push_curve(res, comp, "outlet gas temperature", "inlet temperature", "K", "K", temps.clone(), t_out);

    let max_co = co_conv.iter().copied().fold(0.0_f64, f64::max);
    let max_nox = nox_conv.iter().copied().fold(0.0_f64, f64::max);
    let dp_dpf_end = dp_dpf.last().copied().unwrap_or(0.0);
    let dp_mono_end = dp_mono.last().copied().unwrap_or(0.0);

    if let Some(t50) = find_t50(&temps, &co_conv) {
        push_metric(res, comp, "CO light-off T50", t50, "K");
    }
    if let Some(t50_nox) = find_t50(&temps, &nox_conv) {
        push_metric(res, comp, "NOx light-off T50", t50_nox, "K");
    }
    push_metric(res, comp, "max CO conversion", max_co, "-");
    push_metric(res, comp, "max NOx conversion", max_nox, "-");
    push_metric(res, comp, "DPF pressure drop at T_max", dp_dpf_end, "Pa");
    push_metric(res, comp, "monolith pressure drop at T_max", dp_mono_end, "Pa");
    if use_dpf {
        push_metric(res, comp, "DPF filtration area", filt_area, "m^2");
        push_metric(res, comp, "DPF soot cake thickness", cake_thk, "m");
    }

    push_scalar_channel(res, comp, "max CO conversion", "-", max_co);
    push_scalar_channel(res, comp, "max NOx conversion", "-", max_nox);
    push_scalar_channel(res, comp, "DPF pressure drop", "Pa", dp_dpf_end);

    log(format!(
        "{comp}: {mode} sweep {t_min:.0}–{t_max:.0} K: max CO conv = {max_co:.3}, max NOx conv = {max_nox:.3}, DPF dP(T_max) = {dp_dpf_end:.1} Pa"
    ));
    Ok(())
}

fn run_dac_sorbent(p: &P<'_>, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let dp = DacSorbentParams::try_read(p)?;
    let iso_str = dp.isotherm;
    let mut sorbent = SorbentMaterial::amine_silica();
    sorbent.isotherm = if iso_str == "Langmuir" { IsothermModel::Langmuir } else { IsothermModel::Toth };
    sorbent.q_max_mol_kg = dp.q_max;
    sorbent.dh_ads_j_mol = dp.dh_ads;

    let cfg = DacBedConfig {
        length_m: dp.length,
        area_m2: dp.area,
        bed_voidage: dp.voidage,
        n_cells: dp.n_cells.clamp(4, 128) as usize,
        ..DacBedConfig::default()
    };

    let y_co2 = dp.y_co2_ppm * 1.0e-6;
    let mut t_ads = dp.t_ads;
    let mut t_des = dp.t_des;

    // Extract adsorption ambient temperature from wired gas supply and desorption T from wired thermal source
    if !analysis_map::is_param_driven(p.comp, "t_ads")
        && let Some(t_g) =
            analysis_map::connected_by_kinds(p.project, p.comp.id, &["gas"], &["gas_ambient", "gas_volume"])
                .iter()
                .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
        && t_g < t_des
    {
        t_ads = t_g;
    }
    if !analysis_map::is_param_driven(p.comp, "t_des")
        && let Some(t_h) = analysis_map::connected_by_kinds(
            p.project,
            p.comp.id,
            &["thermal"],
            &["th_temperature", "temperature_bc", "th_convection", "convection_bc"],
        )
        .iter()
        .find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c))
        && t_h > t_ads
    {
        t_des = t_h;
    }
    let t_ads_dur = dp.t_ads_dur;
    let t_des_dur = dp.t_des_dur;
    let dt = dp.dt;
    let u_ads = dp.u_ads;
    let u_purge = dp.u_purge;

    let q_eq_feed = sorbent.equilibrium_loading(y_co2 * cfg.pressure_pa, t_ads);

    let mut col = DacColumnSolver::new(sorbent.clone(), cfg.clone(), t_ads);
    let cyc = col.run_tsa_cycle(t_ads_dur, t_des_dur, dt, u_ads, u_purge, y_co2, t_ads, t_des);

    let times: Vec<f64> = cyc.history.iter().map(|h| h.0).collect();
    let y_out_ppm: Vec<f64> = cyc.history.iter().map(|h| h.1).collect();
    let loadings: Vec<f64> = cyc.history.iter().map(|h| h.2).collect();
    let bed_temps: Vec<f64> = cyc.history.iter().map(|h| h.3).collect();
    let peak_loading = loadings.iter().copied().fold(0.0_f64, f64::max);

    // Reference isotherm curve at T_ads over p_CO2 in [0, 500 Pa]
    let p_iso: Vec<f64> = (0..=25).map(|i| 500.0 * (i as f64) / 25.0).collect();
    let q_iso: Vec<f64> = p_iso.iter().map(|&pp| sorbent.equilibrium_loading(pp, t_ads)).collect();

    push_series(res, comp, "CO2 loading", "mol/kg", &times, &loadings);
    push_series(res, comp, "bed temperature", "K", &times, &bed_temps);
    push_series(res, comp, "outlet CO2", "ppm", &times, &y_out_ppm);

    push_curve(res, comp, "CO2 loading", "time", "s", "mol/kg", times.clone(), loadings);
    push_curve(res, comp, "bed temperature", "time", "s", "K", times.clone(), bed_temps);
    push_curve(res, comp, "outlet CO2", "time", "s", "ppm", times, y_out_ppm);
    push_curve(res, comp, "adsorption isotherm (T_ads)", "CO2 partial pressure", "Pa", "mol/kg", p_iso, q_iso);

    push_metric(res, comp, "specific thermal energy", cyc.specific_thermal_energy_gj_per_tco2, "GJ/tCO2");
    push_metric(res, comp, "CO2 desorbed", cyc.co2_desorbed_kg, "kg");
    push_metric(res, comp, "CO2 captured fraction", cyc.capture_fraction, "-");
    push_metric(res, comp, "peak CO2 loading", peak_loading, "mol/kg");
    push_metric(res, comp, "equilibrium loading at feed", q_eq_feed, "mol/kg");
    push_metric(res, comp, "mass balance relative error", cyc.mass_balance_rel_err, "-");

    log(format!(
        "{comp}: {iso_str} DAC TSA ({t_ads:.1} <-> {t_des:.1} K): CO2 desorbed = {:.4} kg, STE = {:.2} GJ/tCO2, mass err = {:.2e}",
        cyc.co2_desorbed_kg, cyc.specific_thermal_energy_gj_per_tco2, cyc.mass_balance_rel_err
    ));
    Ok(())
}

/// Runs every `echem_*` component of `project` for `case`, populating `res`.
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_echem(&c.kind)).collect();
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        let p = P { comp, project, case };
        let mut sub = |f: f32| progress((i as f32 + f.clamp(0.0, 1.0)) / n as f32);
        match comp.kind.as_str() {
            P2D_CELL => run_p2d_cell(&p, res, cancel, &mut sub, log)?,
            FUEL_CELL => run_fuel_cell(&p, res, log)?,
            CATALYST_BRICK => run_catalyst_brick(&p, res, cancel, &mut sub, log)?,
            DAC_SORBENT => run_dac_sorbent(&p, res, log)?,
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

// ------------------------------------------------------------------------------------ live builders

/// Builds [`LiIonCellParams`] (with Arrhenius thermal feedback enabled) and `is_spme` for a live
/// circuit-coupled `echem_p2d_cell`.
pub fn build_live_p2d_params(p: &P<'_>) -> Result<(LiIonCellParams, bool), String> {
    let cp = P2dCellParams::try_read(p)?;
    let is_spme = cp.model.starts_with("SPMe");
    let is_lfp = cp.chemistry.contains("LFP");
    let nx = cp.n_cells_x.clamp(2, 64) as usize;
    let nr = cp.n_radial.clamp(2, 32) as usize;

    let mut params = if is_lfp { LiIonCellParams::lfp_graphite() } else { LiIonCellParams::nmc_graphite() };
    params.n_n = nx;
    params.n_s = (nx / 2).max(2);
    params.n_p = nx;
    params.n_r = nr;
    params.area_m2 = cp.area.max(1e-6);
    params.h_cool_w_m2_k = cp.h_cool.max(0.0);
    params.t_ambient_k = cp.temp.clamp(220.0, 500.0);
    params.r_film_n = cp.r_film.max(0.0);
    params.thermal_arrhenius = true;
    params.external_thermal = iface_wired(p.project, p.comp.id, "thermal");
    Ok((params, is_spme))
}

/// Builds [`FuelCellConfig`] for a live circuit/gas/thermal-coupled `echem_fuel_cell`.
pub fn build_live_fuel_cell_config(p: &P<'_>) -> Result<FuelCellConfig, String> {
    let fp = FuelCellParams::try_read(p)?;
    let mut cfg = match fp.tech.as_str() {
        "SOFC" => FuelCellConfig::sofc_default(),
        "PEMWE" => FuelCellConfig::pemwe_default(),
        _ => FuelCellConfig::pemfc_default(),
    };
    cfg.n_cells = fp.n_cells.max(1) as usize;
    cfg.active_area_m2 = fp.active_area.max(1e-6);
    cfg.temp_k = fp.temp.clamp(250.0, 1500.0);
    cfg.p_anode_pa = fp.p_anode.max(100.0);
    cfg.p_cathode_pa = fp.p_cathode.max(100.0);
    cfg.water_activity = fp.water_activity.clamp(1e-3, 1.0);
    cfg.j_lim_a_m2 = fp.j_lim.max(10.0);
    cfg.bop_parasitic_frac = fp.bop_parasitic.clamp(0.0, 0.95);
    Ok(cfg)
}

/// Parsed configuration of a live gas-network `echem_catalyst_brick`.
#[derive(Clone, Debug)]
pub struct LiveCatalystSpec {
    pub has_doc: bool,
    pub has_scr: bool,
    pub geom: MonolithGeometry,
    pub dpf: Option<(DpfConfig, f64)>,
    pub n_cells: usize,
    pub t_init_k: f64,
    /// Fallback trace mole fractions if the upstream gas mechanism lacks a species.
    pub default_y_co: f64,
    pub default_y_no: f64,
    pub default_y_no2: f64,
    pub default_y_nh3: f64,
}

/// Builds [`LiveCatalystSpec`] for a live gas-network `echem_catalyst_brick`.
pub fn build_live_catalyst_spec(p: &P<'_>) -> Result<LiveCatalystSpec, String> {
    let cp = CatalystBrickParams::try_read(p)?;
    let is_train = cp.mode == CAT_MODES[2];
    let has_doc = cp.mode == CAT_MODES[0] || is_train;
    let has_scr = cp.mode == CAT_MODES[1] || is_train;
    let use_dpf = is_train || cp.include_dpf;
    let n_cells = cp.n_cells.clamp(4, 64) as usize;

    let mut geom = MonolithGeometry::default();
    geom.length_m = cp.length.max(1e-3);
    geom.frontal_area_m2 = cp.frontal_area.max(1e-5);
    geom.t_ambient_k = cp.t_min.clamp(200.0, 1500.0);
    if iface_wired(p.project, p.comp.id, "thermal") {
        // Metallic canning / monolith housing wall coupling: h_shell * perimeter / A_front
        let perim = 2.0 * (std::f64::consts::PI * geom.frontal_area_m2).sqrt();
        let h_shell = 500.0;
        geom.ua_per_vol_w_m3_k = h_shell * perim / geom.frontal_area_m2;
    }

    let dpf = if use_dpf {
        let mut dcfg = DpfConfig::default();
        dcfg.length_m = geom.length_m;
        dcfg.frontal_area_m2 = geom.frontal_area_m2;
        dcfg.t_ambient_k = geom.t_ambient_k;
        Some((dcfg, cp.initial_soot.max(0.0)))
    } else {
        None
    };

    Ok(LiveCatalystSpec {
        has_doc,
        has_scr,
        geom,
        dpf,
        n_cells,
        t_init_k: cp.t_min.clamp(200.0, 1500.0),
        default_y_co: cp.y_co_ppm.max(0.0) * 1e-6,
        default_y_no: cp.y_no_ppm.max(0.0) * 1e-6,
        default_y_no2: cp.y_no2_ppm.max(0.0) * 1e-6,
        default_y_nh3: cp.y_nh3_ppm.max(0.0) * 1e-6,
    })
}
