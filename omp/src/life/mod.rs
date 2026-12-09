//! Lifetime, reliability and fatigue engine (roadmap E6): pure post-processing of result channels.
//!
//! A *life monitor* (`ctl_life_*` component) names a result channel of the model ('Component | channel'),
//! and when a run has finished the engine evaluates the channel history and reports damage, life and
//! the model specific quantities as result metrics (and the damage history as a result channel named
//! after the monitor). Nothing of it acts back on the simulation, so the monitors need no interfaces
//! and no co-simulation step; they use the `ctl_` prefix so that the existing control-block
//! whitelists of the domain solvers (thermal network, circuits, refrigerant loops, magnetics) accept
//! them next to their physics.
//!
//! | kind | input channel | model |
//! |---|---|---|
//! | `ctl_life_fatigue` | stress, or any load (scale to Pa) | ASTM E1049 rainflow + S-N (Basquin, Goodman / Gerber / Soderberg / Morrow / Walker, endurance limit, Marin factors) + Miner; spectral Dirlik / narrow band / Tovo-Benasciutti; Steinberg 3-band |
//! | `ctl_life_solder` | temperature | rainflow + Coffin-Manson / Norris-Landzberg (SnPb, SAC), also die attach with custom constants |
//! | `ctl_life_bondwire` | junction temperature | rainflow + LESIT or Bayerer (CIPS 2008) power-cycling life |
//! | `ctl_life_aging` | temperature | Arrhenius / 10 K rule insulation and electrolytic capacitor aging |
//! | `ctl_life_bearing` | radial (axial) load, speed | L10 / L10m with Weibull a1 and a user-given a_life |
//! | `ctl_life_battery` | current (temperature, voltage) | Wang 2011 cycle fade + Schmalstieg-type calendar fade |
//!
//! The numerical building blocks are public and usable without a model: [`rainflow`], [`sn`],
//! [`thermal`], [`spectral`], [`bearing`], [`battery`], and [`monitor::analyze_stress_channel`] /
//! [`fatigue_tool`] for any result channel.
//!
//! Material constants come from the E1 library where they exist ([`sn::SnCurve::from_material`]
//! reads the yield stress, the ultimate strength is tabulated for the built-in alloys).

pub mod battery;
pub mod bearing;
pub mod monitor;
pub mod rainflow;
pub mod sn;
pub mod spectral;
pub mod thermal;

use crate::assemble::P;
use crate::library::{boolean, choice, int, num, text, Cat, CompDef, Dim, ParamDef};
use crate::model::{fmt_num, Component, Project};
use crate::run::{CaseResult, ChannelMeta};
use crate::validate::Issue;
use monitor::*;

/// Kinds of the life monitors.
pub const KINDS: &[&str] = &["ctl_life_fatigue", "ctl_life_solder", "ctl_life_bondwire", "ctl_life_aging", "ctl_life_bearing", "ctl_life_battery"];

/// Whether `kind` is a life monitor.
pub fn is_life(kind: &str) -> bool {
    KINDS.contains(&kind)
}

const RAINFLOW_ONLY: &[&str] = &[METHODS[0]];
const SPECTRAL: &[&str] = &[METHODS[1], METHODS[2], METHODS[3], METHODS[4]];
const STEINBERG_ONLY: &[&str] = &[METHODS[4]];
const SRC_BASQUIN: &[&str] = &[SN_SOURCES[0]];
const SRC_TWO: &[&str] = &[SN_SOURCES[1]];
const SRC_MAT: &[&str] = &[SN_SOURCES[2]];
const WALKER: &[&str] = &["Walker"];
const NL_N: &[&str] = &[SOLDER_PRESETS[0], SOLDER_PRESETS[3]];
const NL_CUSTOM: &[&str] = &[SOLDER_PRESETS[3]];
const LESIT_ONLY: &[&str] = &[WIRE_MODELS[0]];
const BAYERER_ONLY: &[&str] = &[WIRE_MODELS[1]];
const ARRH_ONLY: &[&str] = &[AGING_MODELS[0]];
const RULE_MODELS: &[&str] = &[AGING_MODELS[1], AGING_MODELS[2]];
const CAP_ONLY: &[&str] = &[AGING_MODELS[2]];
const MODIFIED: &[&str] = &[LIFE_MODS[1]];

fn meas(label: &'static str, help: &'static str) -> ParamDef {
    text("meas", label, "Signals", "").help(help)
}

fn t_skip() -> ParamDef {
    num("t_skip", "Ignore until", "Signals", "s", 0.0).help("Start-up transient: samples before this time are not evaluated.")
}

fn t_unit() -> ParamDef {
    choice("t_unit", "Temperature unit of the channel", "Signals", T_UNITS, T_UNITS[0]).help("Auto reads the unit of the channel (K or °C).")
}

fn def(kind: &'static str, name: &'static str, icon: &'static str, chrono: &'static str, description: &'static str, params: Vec<ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D0, cat: Cat::Analysis, also: &[Dim::D3], icon, chrono, description, interfaces: vec![], params }
}

fn fatigue_params() -> Vec<ParamDef> {
    vec![
        meas("Stress channel", "Result channel 'Component | channel' holding the stress or a load that is proportional to it (a spring force, a section moment, a voltage standing for it ...), see 'Stress per channel unit'."),
        num("scale", "Stress per channel unit", "Signals", "Pa/unit", 1.0).help("Stress [Pa] = scale · channel + offset. For a cantilever loaded by the force F at the tip: scale = L·c/I (root bending stress per unit force)."),
        num("offset", "Constant stress offset", "Signals", "Pa", 0.0).help("A static (residual or preload) stress added to the channel; it acts as a mean stress in the rainflow method."),
        t_skip(),
        choice("method", "Method", "Method", METHODS, METHODS[0]).help("Rainflow counts the cycles of the time history. The spectral methods and Steinberg treat the channel as a stationary Gaussian random process described by its Welch PSD (zero mean, mean stress ignored)."),
        num("gate", "Rainflow gate", "Method", "Pa", 0.0).when("method", RAINFLOW_ONLY).help("Reversals smaller than this are not counted (hysteresis filter)."),
        choice("sn_source", "S-N curve from", "S-N curve", SN_SOURCES, SN_SOURCES[0]),
        num("sf", "Fatigue strength coefficient σf'", "S-N curve", "Pa", 900e6).when("sn_source", SRC_BASQUIN).help("Basquin: σa = σf'·(2N)^b (amplitude, N cycles)."),
        num("b", "Fatigue strength exponent b", "S-N curve", "-", -0.09).when("sn_source", SRC_BASQUIN).help("Negative; -0.05 ... -0.12 for metals."),
        num("s1", "Amplitude S1", "S-N curve", "Pa", 450e6).when("sn_source", SRC_TWO),
        num("n1", "Cycles N1", "S-N curve", "-", 1e3).when("sn_source", SRC_TWO),
        num("s2", "Amplitude S2", "S-N curve", "Pa", 200e6).when("sn_source", SRC_TWO),
        num("n2", "Cycles N2", "S-N curve", "-", 1e6).when("sn_source", SRC_TWO),
        text("material", "Material (E1 library id)", "S-N curve", "steel_s355").when("sn_source", SRC_MAT).help("Id or name of a material of the project library or of the built-in library (steel_s355, al_6061_t6, ti_6al_4v, ...). Yield stress from the library, ultimate strength from the alloy table, Shigley's S-N construction."),
        num("su", "Ultimate strength S_u", "S-N curve", "Pa", 510e6).when("sn_source", SRC_BASQUIN).help("Needed by the Goodman and Gerber corrections."),
        num("sy", "Yield strength S_y", "S-N curve", "Pa", 355e6).when("sn_source", SRC_BASQUIN).help("Needed by the Soderberg correction."),
        num("se", "Endurance limit S_e", "S-N curve", "Pa", 0.0).when("sn_source", SRC_BASQUIN).help("Fully reversed amplitude of the specimen below which cycles are not damaging (see 'Below the endurance limit'). 0: no limit."),
        choice("below_limit", "Below the endurance limit", "S-N curve", BELOW, BELOW[0]),
        choice("mean_corr", "Mean stress correction", "Mean stress and derating", MEAN_RULES, MEAN_RULES[0]).help("Fully reversed amplitude equivalent to (σa, σm): Goodman σa/(1-σm/Su), Gerber σa/(1-(σm/Su)²), Soderberg σa/(1-σm/Sy), Morrow σa/(1-σm/σf'), Walker σmax^(1-γ)·σa^γ. A compressive mean stress gets no credit."),
        num("walker_gamma", "Walker exponent γ", "Mean stress and derating", "-", 0.5).when("mean_corr", WALKER),
        num("k_surface", "Marin surface factor k_a", "Mean stress and derating", "-", 1.0),
        num("k_size", "Marin size factor k_b", "Mean stress and derating", "-", 1.0),
        num("k_load", "Marin load factor k_c", "Mean stress and derating", "-", 1.0).help("Bending 1, axial 0.85, torsion 0.59."),
        num("k_temp", "Marin temperature factor k_d", "Mean stress and derating", "-", 1.0),
        num("k_rel", "Marin reliability factor k_e", "Mean stress and derating", "-", 1.0).help("90 %: 0.897, 99 %: 0.814 (Shigley)."),
        num("k_misc", "Marin miscellaneous factor k_f", "Mean stress and derating", "-", 1.0),
        int("psd_segments", "PSD segments", "Spectral", 8).when("method", SPECTRAL).help("Welch averaging: number of 50 % overlapping Hann segments."),
        num("f_min", "Band start", "Spectral", "Hz", 0.0).when("method", SPECTRAL),
        num("f_max", "Band end (0: up to Nyquist)", "Spectral", "Hz", 0.0).when("method", SPECTRAL),
        num("st_zallow", "Allowable amplitude Z", "Steinberg", "channel unit", 1e-3).when("method", STEINBERG_ONLY).help("Amplitude of the (scaled) channel that survives N_ref cycles when applied constantly; Steinberg: 0.00022·B/(C·h·r·√L) in inches."),
        num("st_nref", "Reference cycles N_ref", "Steinberg", "-", 2e7).when("method", STEINBERG_ONLY),
        num("st_b", "Fatigue exponent", "Steinberg", "-", 6.4).when("method", STEINBERG_ONLY).help("N1/N2 = (S2/S1)^b; 6.4 for electronics."),
        num("st_fn", "Natural frequency (0: from the PSD)", "Steinberg", "Hz", 0.0).when("method", STEINBERG_ONLY),
    ]
}

fn solder_params() -> Vec<ParamDef> {
    vec![
        meas("Temperature channel", "Temperature history of the joint or die attach layer, 'Component | temperature'."),
        t_unit(),
        t_skip(),
        choice("preset", "Life law", "Life law", SOLDER_PRESETS, SOLDER_PRESETS[1]).help("Coffin-Manson: N = N_ref (ΔT_ref/ΔT)^n. Norris-Landzberg adds the frequency and peak temperature terms: N = N_ref (ΔT_ref/ΔT)^n (f/f_ref)^m exp[Ea/k (1/Tmax - 1/Tmax_ref)]."),
        num("n_exp", "Swing exponent n", "Life law", "-", 2.0).when("preset", NL_N),
        num("f_exp", "Frequency exponent m", "Life law", "-", 0.33).when("preset", NL_CUSTOM),
        num("ea_k", "Activation temperature Ea/k", "Life law", "K", 1414.0).when("preset", NL_CUSTOM),
        num("n_ref", "Reference life N_ref", "Reference test", "cycles", 3000.0).help("Cycles to failure of the joint measured (or specified) at the reference conditions below; the characteristic life of a thermal-cycling test."),
        num("dt_ref", "Reference swing ΔT_ref", "Reference test", "K", 165.0).help("-40 to 125 °C: 165 K."),
        num("f_ref", "Reference frequency f_ref", "Reference test", "1/day", 24.0).help("Cycles per day of the reference test (one per hour: 24)."),
        num("tmax_ref", "Reference peak temperature", "Reference test", "K", 398.15),
        num("gate", "Smallest swing counted", "Method", "K", 1.0),
        num("cycles_per_day", "Cycle frequency (0: from the run)", "Method", "1/day", 0.0).help("Frequency in the Norris-Landzberg term. 0: the cycles counted in the run divided by its duration."),
    ]
}

fn bondwire_params() -> Vec<ParamDef> {
    vec![
        meas("Junction temperature channel", "Chip or junction temperature, 'Component | temperature'."),
        t_unit(),
        t_skip(),
        choice("model", "Life model", "Life law", WIRE_MODELS, WIRE_MODELS[0]).help("LESIT: N = A ΔT^α exp(Ea/(kB·Tjm)). Bayerer et al. (CIPS 2008): N = K ΔT^β1 exp(β2/Tjmin) ton^β3 I^β4 V^β5 D^β6."),
        num("a", "Technology coefficient A", "LESIT", "-", 3.025e5).when("model", LESIT_ONLY).help("Constant of the LESIT power-cycling fit (Held et al. 1997, Al2O3 DBC IGBT modules; ΔT in K). Replace it with your own fit for other module technologies."),
        num("alpha", "Swing exponent α", "LESIT", "-", -5.039).when("model", LESIT_ONLY),
        num("ea_ev", "Activation energy", "LESIT", "eV", 0.6172852).when("model", LESIT_ONLY).help("9.89e-20 J = 0.6172852 eV (Held et al. 1997)."),
        num("t_on", "Heating pulse t_on", "Bayerer", "s", 1.0).when("model", BAYERER_ONLY),
        num("i_foot", "Current per bond foot", "Bayerer", "A", 10.0).when("model", BAYERER_ONLY),
        num("v_class", "Blocking voltage class", "Bayerer", "V", 1200.0).when("model", BAYERER_ONLY),
        num("d_wire", "Bond wire diameter", "Bayerer", "µm", 300.0).when("model", BAYERER_ONLY),
        num("gate", "Smallest swing counted", "Method", "K", 1.0),
    ]
}

fn aging_params() -> Vec<ParamDef> {
    vec![
        meas("Temperature channel", "Hot-spot / core temperature of the insulation or capacitor, 'Component | temperature'."),
        t_unit(),
        t_skip(),
        choice("model", "Aging law", "Life law", AGING_MODELS, AGING_MODELS[0]).help("Arrhenius: L = L_ref exp[Ea/k (1/T - 1/T_ref)]. 10 K rule: the life halves for every 'doubling' K. The capacitor law adds the voltage derating (V/V_rated)^-n."),
        num("l_ref", "Life at the reference temperature", "Life law", "h", 20000.0),
        num("t_ref_c", "Reference temperature", "Life law", "°C", 105.0),
        num("ea_ev", "Activation energy", "Life law", "eV", 1.0).when("model", ARRH_ONLY),
        num("doubling", "Temperature for halving the life", "Life law", "K", 10.0).when("model", RULE_MODELS),
        num("v_ratio", "Applied / rated voltage", "Life law", "-", 1.0).when("model", CAP_ONLY),
        num("v_exp", "Voltage exponent n", "Life law", "-", 0.0).when("model", CAP_ONLY).help("0: no voltage derating; 3 ... 5 are used for electrolytic capacitors."),
    ]
}

fn bearing_params() -> Vec<ParamDef> {
    vec![
        meas("Radial load channel", "Channel of the radial bearing load, 'Component | channel' (a force, or a torque scaled by 1/r to the tooth force)."),
        num("scale", "Force per channel unit", "Signals", "N/unit", 1.0),
        num("offset", "Force offset", "Signals", "N", 0.0),
        text("ax_meas", "Axial load channel (optional)", "Signals", ""),
        num("ax_scale", "Axial force per channel unit", "Signals", "N/unit", 1.0),
        text("speed_meas", "Speed channel (empty: constant speed)", "Signals", ""),
        num("speed_scale", "rpm per channel unit", "Signals", "rpm/unit", 1.0).help("1 for a channel in rpm, 9.5493 for rad/s."),
        num("rpm", "Constant speed", "Signals", "rpm", 1000.0),
        t_skip(),
        choice("type", "Bearing type", "Bearing", BEARING_KINDS, BEARING_KINDS[0]).help("Life exponent p = 3 for ball, 10/3 for roller bearings."),
        num("c_dyn", "Basic dynamic load rating C", "Bearing", "N", 50000.0).help("Rated load for 10^6 revolutions at 90 % reliability, from the bearing maker's data for your bearing. The default is a generic round number for a mid-size deep groove ball bearing."),
        num("x_fac", "Radial factor X", "Bearing", "-", 1.0).help("P = X·Fr + Y·Fa."),
        num("y_fac", "Axial factor Y", "Bearing", "-", 0.0),
        choice("life_mod", "Life", "Modified life", LIFE_MODS, LIFE_MODS[0]).help("Basic rating life L10 = (C/P)^p million revolutions (Lundberg-Palmgren; the ISO 281 basic rating life). Modified life L10m = a1·a_life·L10: a1 the Weibull reliability factor (or your own), a_life the life modification factor for fatigue limit, lubrication and contamination that you take from the bearing maker's method or your own data (1: none). A detailed rating with the inner bearing geometry is not included."),
        num("reliability", "Reliability", "Modified life", "%", 90.0).when("life_mod", MODIFIED).help("Survival probability of the life: a1 = [ln(1/R)/ln(1/0.9)]^(1/e) from the two-parameter Weibull law (Harris and Kotzalas); 90 % gives a1 = 1. With the default slope e = 1.5: 95 % 0.62, 99 % 0.21."),
        num("weibull_e", "Weibull slope e", "Modified life", "-", 1.5).when("life_mod", MODIFIED).help("Slope of the Weibull life distribution of the bearing population (about 1.1 in the original Lundberg-Palmgren theory, 1.5 and more for modern clean steels)."),
        num("a1_user", "Reliability factor a1 (0: from the reliability)", "Modified life", "-", 0.0).when("life_mod", MODIFIED).help("Direct a1 from your own data; a value above 0 replaces the Weibull factor."),
        num("a_life", "Life modification factor a_life", "Modified life", "-", 1.0).when("life_mod", MODIFIED).help("Factor on the life for the fatigue limit, lubrication film and contamination: take it from the bearing maker's rating method or from your own data. 1: no modification. L10m = a1·a_life·L10."),
    ]
}

fn battery_params() -> Vec<ParamDef> {
    vec![
        meas("Current channel", "Cell or pack current [A], 'Component | channel' (the sign does not matter)."),
        t_skip(),
        text("t_meas", "Temperature channel (optional)", "Signals", ""),
        t_unit(),
        num("t_cell", "Cell temperature without a channel", "Signals", "°C", 25.0),
        text("v_meas", "Voltage channel (optional)", "Signals", ""),
        num("v_cal", "Cell voltage without a channel", "Signals", "V", 3.7).help("Storage voltage of the calendar law."),
        num("cap_ah", "Nominal capacity", "Cell", "Ah", 2.3),
        num("eol", "End of life: capacity loss", "Cell", "%", 20.0),
        boolean("calendar", "Calendar fade", "Cell", true),
        num("cycle_scale", "Cycle fade scale", "Calibration", "-", 1.0),
        num("cal_scale", "Calendar fade scale", "Calibration", "-", 1.0),
    ]
}

/// Component definitions of the life monitors (for `library::build_library`).
pub fn defs() -> Vec<CompDef> {
    vec![
        def(
            "ctl_life_fatigue",
            "Fatigue Monitor (rainflow, S-N, spectral)",
            "FAT",
            "Post-processing: ASTM E1049 rainflow + Basquin S-N + Palmgren-Miner; Dirlik / narrow band / Tovo-Benasciutti spectral damage; Steinberg three-band",
            "Fatigue damage of a stress, load or displacement channel at the end of a run (no interfaces, nothing acts back on the simulation). Rainflow: the history is reduced to reversals, counted by the ASTM E1049 three-point rule (half cycles from the residue), every cycle (range, mean) gets its life from the S-N curve σa = σf'(2N)^b after the mean-stress correction (Goodman, Gerber, Soderberg, Morrow, Walker) and the Marin derating, and the damage is the Palmgren-Miner sum Σ n/N (failure at 1). Spectral: the Welch PSD of the channel gives the moments m0, m1, m2, m4 and the expected damage by Dirlik's range density, the narrow-band Rayleigh approximation or Tovo-Benasciutti; the three are always reported. Steinberg: three-band technique (1σ, 2σ, 3σ for 68.3 / 27.1 / 4.33 % of the time) with the exponent 6.4. The S-N curve is given by Basquin constants, two points or an E1 library material. Metrics: damage, life [h] and number of repeats of the run to failure, cycles counted, extreme ranges; result channel: damage history.",
            fatigue_params(),
        ),
        def(
            "ctl_life_solder",
            "Solder / Die-Attach Fatigue (Coffin-Manson, Norris-Landzberg)",
            "SLD",
            "Post-processing: rainflow of a temperature history + Coffin-Manson / Norris-Landzberg thermal-cycling life of solder joints and die attach",
            "Thermal-cycling damage of a solder joint, BGA / chip-scale ball or die-attach layer from its temperature history. The history is rainflow counted; each temperature cycle (swing ΔT, peak Tmax) consumes 1/N of the life, N = N_ref (ΔT_ref/ΔT)^n (f/f_ref)^m exp[Ea/k (1/Tmax - 1/Tmax_ref)] (Norris-Landzberg / IPC-9701 form; Coffin-Manson alone with m = 0, Ea = 0). Presets: SnPb eutectic (n = 1.9, m = 1/3, Ea/k = 1414 K), SAC (Pan et al.: 2.65, 0.136, 2185 K) or custom constants for die attach layers. N_ref is the life at the reference test (ΔT_ref, f_ref, Tmax_ref). Damage sums by Miner's rule.",
            solder_params(),
        ),
        def(
            "ctl_life_bondwire",
            "Bond-Wire / Power Cycling Life (LESIT, Bayerer)",
            "WIRE",
            "Post-processing: rainflow of a junction temperature + LESIT or Bayerer (CIPS 2008) power-cycling life of IGBT / SiC modules",
            "Power-cycling life of the bond wires, chip solder and die attach of IGBT and SiC modules from the junction temperature history (a heat node of the model). Each rainflow cycle (swing ΔTj, mean Tjm) consumes 1/N: LESIT N = A ΔT^α exp(Ea/(kB·Tjm)) with the constants of the LESIT project (Held et al. 1997: A = 3.025e5, α = -5.039, Ea = 9.89e-20 J), or Bayerer et al. (CIPS 2008) N = 9.34e14 ΔT^-4.416 exp(1285/Tjmin) t_on^-0.463 I^-0.716 (V/100)^-0.761 D^-0.5. Miner's rule sums the damage; the life assumes the run is the repeated mission profile.",
            bondwire_params(),
        ),
        def(
            "ctl_life_aging",
            "Thermal Aging (Arrhenius, 10 K rule, capacitor)",
            "AGE",
            "Post-processing: time integral of 1/L(T) with Arrhenius or 10 K rule life of insulation and electrolytic capacitors",
            "Thermal aging of insulation (winding, cable, PCB laminate) and electrolytic capacitors from a temperature channel: damage D = ∫ dt / L(T(t)) with L = L_ref exp[Ea/k (1/T - 1/T_ref)] (Arrhenius) or L = L_ref 2^((T_ref - T)/10 K) (10 K rule; Montsinger's rule for insulation, the 'Lx = L0·2^((T0 - Tc)/10)' capacitor law of the manufacturers) and an optional voltage derating (V/V_rated)^-n. Reports the damage, the life in hours if the run repeats, the mean aging acceleration against the reference temperature and the peak temperature.",
            aging_params(),
        ),
        def(
            "ctl_life_bearing",
            "Bearing Life (L10 / L10m)",
            "L10",
            "Post-processing: basic and modified rating life of a rolling bearing from load and speed channels",
            "Rolling bearing life of a shaft or gearbox bearing from the radial (and axial) load channel and the speed. P = X·Fr + Y·Fa follows the load history; the equivalent load of the varying duty is Pm = (∫ n P^p dt / ∫ n dt)^(1/p) (p = 3 ball, 10/3 roller), L10 = (C/Pm)^p million revolutions and L10h = 10^6 L10 / (60 n_m) hours. Modified life L10m = a1·a_life·L10 with the Weibull reliability factor a1 (or your own a1) and the life modification factor a_life that you enter (from the bearing maker's method or your own data; 1 = none). Damage = revolutions in the run / (L10m·10^6). The inner bearing geometry and tilting are not modelled: take the equivalent load from a bearing analysis for that.",
            bearing_params(),
        ),
        def(
            "ctl_life_battery",
            "Li-ion Capacity Fade (calendar + cycle)",
            "SOH",
            "Post-processing: empirical Li-ion cycle fade (Wang 2011) and calendar fade (Schmalstieg form) from current, temperature and voltage",
            "Capacity fade of a Li-ion cell or pack from its current (temperature, voltage) history. Cycle fade after Wang et al. 2011 (LiFePO4): loss[%] = B(c) exp[(-31700 + 370.3 c)/(R T)] Ah^0.55 with C-rate c and charge throughput Ah; calendar fade of the form of Schmalstieg et al. 2014: loss[%] = 100 (7.543 V - 23.75)·10^6 exp(-6976/T) t_days^0.75. Both advance step by step through the equivalent throughput / age, so varying conditions are handled; calibration scales fit other cells. Reports the capacity loss (also as a history channel), remaining capacity and the repeats of the run until the end-of-life loss.",
            battery_params(),
        ),
    ]
}

/// Help text of a life monitor kind (component notes).
pub fn notes(kind: &str) -> &'static str {
    match kind {
        "ctl_life_fatigue" => "Life monitors read a result channel after the run; they have no interfaces and do not influence the simulation. 'Stress channel' is 'Component | channel' of any time history; stress [Pa] = scale · channel + offset. Rainflow counting follows ASTM E1049 (three-point rule, residue as half cycles). S-N: σa = σf'·(2N)^b with the endurance limit, mean stress corrections and Marin factors; Miner damage D = Σ n/N, failure at D = 1; 'life' assumes the run is repeated. Spectral methods use the Welch PSD of the zero-mean channel (needs uniform output steps: set the study's output step) and the range density of Dirlik (1985), the Rayleigh narrow-band formula or Tovo-Benasciutti; the Steinberg method evaluates the 1σ / 2σ / 3σ bands with the fatigue exponent 6.4. For a constant-amplitude sine of n cycles the damage is n/N(σa) up to the half cycles at the ends of the history.",
        "ctl_life_solder" | "ctl_life_bondwire" => "Life monitors read a temperature channel after the run. Temperature cycles are extracted by ASTM E1049 rainflow counting (swing, mean, count 1 or 0.5); every cycle consumes count/N of the life, N from the selected thermal-cycling law, damage by Miner's rule. Life [h] and repeats assume the simulated profile repeats until failure; the cycle history of a short run is therefore a mission profile, not the test duration.",
        "ctl_life_aging" => "Reads a temperature channel after the run: damage = ∫ dt / L(T), failure at 1. Arrhenius L = L_ref·exp[Ea/k·(1/T - 1/T_ref)], 10 K rule L = L_ref·2^((T_ref - T)/10). 'Mean aging acceleration' is the time average of L_ref / L(T).",
        "ctl_life_bearing" => "Reads the radial (and axial) load and speed channels after the run. L10 = (C/P)^p million revolutions at 90 % reliability; modified life L10m = a1·a_life·L10 with the Weibull reliability factor a1 and the life modification factor a_life you enter (1 = none). Load [N] = scale · channel + offset, speed [rpm] = speed scale · channel. A torque channel needs 'Force per channel unit' = 1 / lever arm (e.g. the pitch radius of the gear).",
        "ctl_life_battery" => "Reads the current (and optionally temperature and voltage) channels after the run and advances the cycle (Wang 2011, Ah throughput) and calendar (age^0.75) capacity fade through equivalent throughput / age. The laws are fits to specific cells: use the calibration scales for yours. Life repeats the run at constant conditions until the end-of-life loss.",
        _ => "",
    }
}

fn split_meas(s: &str) -> Option<(&str, &str)> {
    s.split_once('|').or_else(|| s.split_once(" / ")).map(|(a, b)| (a.trim(), b.trim()))
}

/// Model checks of the life monitors.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| is_life(&c.kind)) {
        let pp = P { comp: c, project: p, case: 0 };
        let err = |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        let warn = |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
        // channels named in the attributes: 'Component | channel' of an existing component
        let chans: &[&str] = if c.kind == "ctl_life_battery" {
            &["meas", "t_meas", "v_meas"]
        } else if c.kind == "ctl_life_bearing" {
            &["meas", "ax_meas", "speed_meas"]
        } else {
            &["meas"]
        };
        for (i, key) in chans.iter().enumerate() {
            let s = pp.text(key);
            let s = s.trim();
            if s.is_empty() {
                if i == 0 {
                    warn(out, "no measured channel ('Component | channel'): the monitor reports nothing".into());
                }
                continue;
            }
            match split_meas(s) {
                Some((comp, _)) if !p.components.iter().any(|x| x.name == comp) => err(out, format!("channel '{s}': no component '{comp}'")),
                Some((comp, _)) if p.components.iter().any(|x| x.name == comp && is_life(&x.kind)) => err(out, format!("channel '{s}': a life monitor has no channels to measure (its results appear after the run)")),
                Some(_) => {}
                None => warn(out, format!("channel '{s}' is not 'Component | channel'; it must name a unique channel")),
            }
        }
        let pos = |out: &mut Vec<Issue>, key: &str, what: &str| {
            if let Ok(v) = pp.num(key) {
                if !(v > 0.0) {
                    err(out, format!("{what} must be positive"));
                }
            }
        };
        match c.kind.as_str() {
            "ctl_life_fatigue" => {
                let src = pp.choice("sn_source");
                if src == SN_SOURCES[0] {
                    pos(out, "sf", "the fatigue strength coefficient σf'");
                    if let Ok(b) = pp.num("b") {
                        if !(b < 0.0) {
                            err(out, "the fatigue strength exponent b must be negative".into());
                        }
                    }
                } else if src == SN_SOURCES[2] {
                    let id = pp.text("material");
                    match p.material(id.trim()) {
                        None => err(out, format!("material '{}' not found in the project or the built-in library", id.trim())),
                        Some(m) => {
                            if let Err(e) = sn::SnCurve::from_material(&m) {
                                err(out, e);
                            }
                        }
                    }
                } else if let Err(e) = sn::SnCurve::from_two_points(pp.num("s1").unwrap_or(0.0), pp.num("n1").unwrap_or(0.0), pp.num("s2").unwrap_or(0.0), pp.num("n2").unwrap_or(0.0)) {
                    err(out, e);
                }
                for k in ["k_surface", "k_size", "k_load", "k_temp", "k_rel", "k_misc"] {
                    pos(out, k, "the Marin factors");
                }
                let mc = pp.choice("mean_corr");
                if src != SN_SOURCES[2] && matches!(mc.as_str(), "Goodman" | "Gerber") && pp.num("su").is_ok_and(|v| v <= 0.0) {
                    err(out, format!("the {mc} correction needs the ultimate strength S_u"));
                }
                if src != SN_SOURCES[2] && mc == "Soderberg" && pp.num("sy").is_ok_and(|v| v <= 0.0) {
                    err(out, "the Soderberg correction needs the yield strength S_y".into());
                }
                let method = pp.choice("method");
                if method == METHODS[4] {
                    pos(out, "st_zallow", "the allowable amplitude Z");
                    pos(out, "st_nref", "the reference cycles");
                    pos(out, "st_b", "the Steinberg exponent");
                }
                if SPECTRAL.contains(&method.as_str()) && c.params.get("psd_segments").is_some_and(|v| matches!(v, crate::model::Value::Int(i) if *i < 0)) {
                    err(out, "the number of PSD segments must not be negative".into());
                }
                if p.study.out_dt <= 0.0 && method != METHODS[0] {
                    warn(out, "spectral fatigue needs a uniform output step (set the study's output step)".into());
                }
            }
            "ctl_life_solder" => {
                for (k, w) in [("n_ref", "the reference life"), ("dt_ref", "the reference swing"), ("f_ref", "the reference frequency"), ("tmax_ref", "the reference peak temperature")] {
                    pos(out, k, w);
                }
            }
            "ctl_life_bondwire" => {
                if pp.choice("model") == WIRE_MODELS[0] {
                    pos(out, "a", "the LESIT coefficient A");
                } else {
                    for (k, w) in [("t_on", "t_on"), ("i_foot", "the current per bond foot"), ("v_class", "the voltage class"), ("d_wire", "the wire diameter")] {
                        pos(out, k, w);
                    }
                }
            }
            "ctl_life_aging" => pos(out, "l_ref", "the reference life"),
            "ctl_life_bearing" => {
                pos(out, "c_dyn", "the dynamic load rating C");
                if pp.choice("life_mod") == LIFE_MODS[1] {
                    pos(out, "a_life", "the life modification factor a_life");
                }
            }
            "ctl_life_battery" => {
                pos(out, "cap_ah", "the nominal capacity");
                pos(out, "eol", "the end-of-life capacity loss");
            }
            _ => {}
        }
    }
}

/// Evaluates all life monitors of `project` on the finished run `res` (after the study; hook of
/// `run::run_case_with_mode`): appends their metrics `(monitor, name, value, unit)` and the history
/// channels to `res` and returns log lines. A monitor that cannot be evaluated only logs a warning.
pub fn finalize(project: &Project, case: usize, res: &mut CaseResult) -> Vec<String> {
    let mut log = vec![];
    if res.error.is_some() || res.time.len() < 2 {
        return log;
    }
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_life(&c.kind)).collect();
    for c in comps {
        let p = P { comp: c, project, case };
        match evaluate(&p, res) {
            Ok(rep) => {
                for (n, v, u) in &rep.metrics {
                    res.metrics.push((c.name.clone(), n.clone(), *v, u.clone()));
                }
                if !rep.hist.is_empty() {
                    let mut data = vec![0.0; res.time.len()];
                    for (k, v) in rep.hist.iter().enumerate() {
                        if rep.offset + k < data.len() {
                            data[rep.offset + k] = *v;
                        }
                    }
                    res.channels.push(ChannelMeta { comp: c.name.clone(), name: rep.hist_name.clone(), unit: rep.hist_unit.clone() });
                    res.data.push(data);
                }
                let show = |n: &str| rep.get(n).map(|v| format!("{n} {}", fmt_num(v)));
                let parts: Vec<String> = ["damage", "life", "capacity loss", "L10h", "cycles counted"].iter().filter_map(|n| show(n)).collect();
                log.push(format!("life monitor {}: {}{}", c.name, parts.join(", "), if rep.note.is_empty() { String::new() } else { format!(" ({})", rep.note) }));
            }
            Err(e) => log.push(format!("warning: life monitor {}: {e}", c.name)),
        }
    }
    log
}

fn jnum(a: &serde_json::Value, k: &str, d: f64) -> f64 {
    a.get(k).and_then(|v| v.as_f64()).unwrap_or(d)
}

/// Fatigue analysis of any result channel for the MCP tool `fatigue_analysis` and the CLI. Arguments
/// (JSON object): `channel` ('Component | channel', required), `method` (rainflow | dirlik | narrow_band |
/// tovo_benasciutti | steinberg), `scale`, `offset` (stress [Pa] = scale · channel + offset), `t_skip`, `gate`,
/// `sf`, `b` (Basquin), `su`, `se`, `mean_correction` (none | goodman | gerber | soderberg | morrow),
/// `psd_segments`, `f_min`, `f_max`, `z_allow`, `n_ref`, `steinberg_b`, `natural_frequency`.
pub fn fatigue_tool(res: &CaseResult, a: &serde_json::Value) -> Result<String, String> {
    let q = a.get("channel").and_then(|v| v.as_str()).ok_or("'channel' ('Component | channel') is required")?;
    let method = match a.get("method").and_then(|v| v.as_str()).unwrap_or("rainflow") {
        "rainflow" => METHODS[0],
        "dirlik" => METHODS[1],
        "narrow_band" => METHODS[2],
        "tovo_benasciutti" => METHODS[3],
        "steinberg" => METHODS[4],
        o => return Err(format!("unknown method '{o}' (rainflow, dirlik, narrow_band, tovo_benasciutti, steinberg)")),
    };
    let curve = curve_from_args(jnum(a, "sf", 900e6), jnum(a, "b", -0.09), jnum(a, "su", 0.0), jnum(a, "se", 0.0), a.get("mean_correction").and_then(|v| v.as_str()).unwrap_or("none"));
    if !(curve.sf > 0.0) || !(curve.b < 0.0) {
        return Err("Basquin needs sf > 0 and b < 0".into());
    }
    let sa = StressAnalysis {
        curve,
        gate: jnum(a, "gate", 0.0),
        nseg: jnum(a, "psd_segments", 8.0).max(0.0) as usize,
        f_min: jnum(a, "f_min", 0.0),
        f_max: jnum(a, "f_max", 0.0),
        steinberg: spectral::Steinberg { z_allow: jnum(a, "z_allow", 1e-3), n_ref: jnum(a, "n_ref", 2e7), b: jnum(a, "steinberg_b", 6.4) },
        fn_hz: jnum(a, "natural_frequency", 0.0),
    };
    let r = analyze_stress_channel(res, q, jnum(a, "scale", 1.0), jnum(a, "offset", 0.0), method, &sa, jnum(a, "t_skip", 0.0))?;
    let mut s = format!("fatigue of '{q}' by {method} (case {}):\n", res.case);
    for (n, v, u) in &r.metrics {
        s += &format!("  {n}: {} {u}\n", fmt_num(*v));
    }
    if !r.note.is_empty() {
        s += &format!("  note: {}\n", r.note);
    }
    Ok(s)
}
