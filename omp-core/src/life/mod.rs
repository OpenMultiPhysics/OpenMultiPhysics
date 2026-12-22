//! Lifetime, reliability, accelerated life testing (ALT), and fatigue engine: pure post-processing
//! of simulation result channels.
//!
//! A *life monitor* (`ctl_life_*` component) names one or more result channels of the model
//! ('Component | channel'), and when a run has finished the engine evaluates the channel history
//! and reports raw damage, damage rate, operating time/years, Weibull B10/B1 reliability lives,
//! and mechanism-specific quantities as result metrics (plus a history channel named after the
//! monitor). Monitors do not act back on the simulation, so they need no interfaces and no
//! co-simulation step; they use the `ctl_` prefix so domain solver whitelists accept them
//! alongside any physics.
//!
//! | kind | input channel(s) | model |
//! |---|---|---|
//! | `ctl_life_fatigue` | stress / load (scale to Pa) | ASTM E1049 rainflow + S-N (Basquin, Goodman / Gerber / Soderberg / Morrow / Walker, endurance limit, Marin factors) + Miner; Strain-Life LCF (Coffin–Manson–Basquin + Morrow/SWT + Neuber); spectral Dirlik / narrow band / Tovo–Benasciutti; Steinberg 3-band |
//! | `ctl_life_solder` | temperature | rainflow + Coffin–Manson / Norris–Landzberg (SnPb, SAC305) / Engelmaier / Darveaux $\Delta W$ |
//! | `ctl_life_bondwire` | junction temperature (optional current) | timed rainflow + LESIT or Bayerer (CIPS 2008) with Si IGBT / SiC MOSFET / Cu+Ag sinter presets |
//! | `ctl_life_aging` | temperature | Arrhenius / 10 K rule / IEC insulation classes + Simoni / Emsley–Stevens cellulose DP / Gillen elastomer / Wagner oxidation / LED L70 |
//! | `ctl_life_bearing` | radial (axial) load, speed | L10 / L10m with Weibull $a_1$ and user-given $a_{\text{life}}$ |
//! | `ctl_life_battery` | current (temperature, voltage) | Wang 2011 LiFePO4 or Schmalstieg 2014 NMC/NCA + resistance rise + rainflow DOD + Li-plating risk |
//! | `ctl_life_alt` | stress temperature (optional voltage/stress, RH) | Arrhenius, Peck T+RH, Norris–Landzberg, Inverse Power Law, Eyring–Hallberg–Peck AF, equivalent field time, zero-failure Lipson–Sheth ALT sizing |
//! | `ctl_life_power_module` | $T_j$ (optional $T_c$, $I$, $V_{\text{dc}}$) | multi-mechanism Si/SiC power module (CIPS 08 bondwire + solder NL/Engelmaier/Darveaux + DBC/AMB delamination) with competing-risks series Weibull synthesis |
//! | `ctl_life_semiconductor` | $T_j$ (optional $V$, $I$) | die-level TDDB (E, 1/E, V), Black electromigration + Blech limit, NBTI/PBTI R–D + AC recovery, HCI, and cosmic-ray FIT with altitude scaling |
//! | `ctl_life_capacitor` | ambient/case temp (optional $V_{\text{dc}}$, ripple $I$) | Al-Electrolytic & MKP Film DC-link capacitor with ESR ripple hotspot thermal model, voltage power law, and Peck RH |
//! | `ctl_life_creep` | stress, temperature | Larson–Miller, Norton–Bailey + Monkman–Grant, Robinson life-fraction, bilinear creep–fatigue interaction |
//! | `ctl_life_crack` | stress or $\Delta K$ | LEFM fatigue crack growth (Paris–Erdogan, Walker, Forman) with $Y(a/W)$ geometry factors |
//! | `ctl_life_gear` | pinion torque, speed | tooth-root bending & Hertzian flank pitting durability via [`crate::gears::iso6336`] |
//! | `ctl_life_wear` | contact force or pressure, velocity (optional temp) | Archard sliding wear and Knapp / Franc–Michel hydraulic cavitation erosion |
//! | `ctl_life_mission` | target monitor / `ctl_lut1d` / `ctl_lut2d` / `TableAsset` | multi-case weighted mission profile combiner + inter-case macro thermal swings + LUT duty histogram |

pub mod aging;
pub mod alt;
pub mod battery;
pub mod bearing;
pub mod capacitor;
pub mod domains;
pub mod fe_map;
pub mod mission;
pub mod monitor;
pub mod power_module;
pub mod presets;
pub mod project;
pub mod rainflow;
pub mod semiconductor;
pub mod sn;
pub mod spectral;
pub mod thermal;

use crate::comp_def::{Cat, CompDef, Dim, ParamDef, boolean, choice, int, num, text};
use crate::issue::Issue;
use crate::model::{Component, Project, fmt_num};
use crate::params::P;
use crate::result::ChannelMeta;
use crate::run::CaseResult;
pub use fe_map::{
    FatigueMaterial, FeStressMetric, MeanStressCorrection, evaluate_case_fe_fatigue_map, evaluate_fe_fatigue_map,
    evaluate_fe_fatigue_map_with_positions,
};
use alt::ALT_MODELS;
use battery::BATTERY_CHEMISTRIES;
use capacitor::CAP_PRESETS;
use domains::{CRACK_GEOMS, CRACK_INPUTS, CRACK_LAWS, CREEP_ALLOYS, CREEP_MODELS, GEAR_PRESETS, WEAR_MODELS};
use mission::{LUT_HISTOGRAM_LAWS, MACRO_LAWS, MISSION_MODES, MISSION_WEIGHT_MODES};
use monitor::*;
use power_module::{PM_BONDWIRE_PRESETS, PM_DBC_PRESETS, PM_SOLDER_MODELS};
use project::projection_params;
use semiconductor::SEMI_MODELS;
use thermal::InsulationClass;

/// Kinds of all life monitors.
pub const KINDS: &[&str] = &[
    "ctl_life_fatigue",
    "ctl_life_solder",
    "ctl_life_bondwire",
    "ctl_life_aging",
    "ctl_life_bearing",
    "ctl_life_battery",
    "ctl_life_alt",
    "ctl_life_power_module",
    "ctl_life_semiconductor",
    "ctl_life_capacitor",
    "ctl_life_creep",
    "ctl_life_crack",
    "ctl_life_gear",
    "ctl_life_wear",
    "ctl_life_mission",
];

/// Whether `kind` is a life monitor.
pub fn is_life(kind: &str) -> bool {
    KINDS.contains(&kind)
}

const RAINFLOW_OR_LCF: &[&str] = &[METHODS[0], METHODS[5]];
const LCF_ONLY: &[&str] = &[METHODS[5]];
const SN_METHODS: &[&str] = &[METHODS[0], METHODS[1], METHODS[2], METHODS[3]];
const SPECTRAL: &[&str] = &[METHODS[1], METHODS[2], METHODS[3], METHODS[4]];
const STEINBERG_ONLY: &[&str] = &[METHODS[4]];
const SRC_BASQUIN: &[&str] = &[SN_SOURCES[0]];
const SRC_TWO: &[&str] = &[SN_SOURCES[1]];
const SRC_MAT: &[&str] = &[SN_SOURCES[2]];
const WALKER: &[&str] = &["Walker"];
const NL_N: &[&str] = &[SOLDER_PRESETS[0], SOLDER_PRESETS[3]];
const NL_CUSTOM: &[&str] = &[SOLDER_PRESETS[3]];
const NL_REF: &[&str] = &[SOLDER_PRESETS[0], SOLDER_PRESETS[1], SOLDER_PRESETS[2], SOLDER_PRESETS[3]];
const ENG_OR_DARV: &[&str] = &[SOLDER_PRESETS[4], SOLDER_PRESETS[5]];
const ENG_ONLY: &[&str] = &[SOLDER_PRESETS[4]];
const DARV_ONLY: &[&str] = &[SOLDER_PRESETS[5]];
const LESIT_ONLY: &[&str] = &[WIRE_MODELS[0]];
const BAYERER_ALL: &[&str] = &[WIRE_MODELS[1], WIRE_MODELS[2], WIRE_MODELS[3]];
const ARRH_LIKE: &[&str] =
    &[AGING_MODELS[0], AGING_MODELS[3], AGING_MODELS[4], AGING_MODELS[5], AGING_MODELS[6], AGING_MODELS[7]];
const RULE_MODELS: &[&str] = &[AGING_MODELS[1], AGING_MODELS[2]];
const CAP_OR_SIMONI: &[&str] = &[AGING_MODELS[2], AGING_MODELS[3]];
const INSUL_CLASS_ONLY: &[&str] = &[AGING_MODELS[3]];
const CELLULOSE_ONLY: &[&str] = &[AGING_MODELS[4]];
const ELASTOMER_ONLY: &[&str] = &[AGING_MODELS[5]];
const OXIDATION_ONLY: &[&str] = &[AGING_MODELS[6]];
const LED_ONLY: &[&str] = &[AGING_MODELS[7]];
const MODIFIED: &[&str] = &[LIFE_MODS[1]];
const ALT_TEMP: &[&str] = &[ALT_MODELS[0], ALT_MODELS[1], ALT_MODELS[4]];
const ALT_RH: &[&str] = &[ALT_MODELS[1], ALT_MODELS[4]];
const ALT_STRESS: &[&str] = &[ALT_MODELS[3], ALT_MODELS[4]];
const ALT_NL: &[&str] = &[ALT_MODELS[2]];
const ALT_EYRING: &[&str] = &[ALT_MODELS[4]];
const PM_BW_CUSTOM: &[&str] = &[PM_BONDWIRE_PRESETS[4]];
const PM_BW_BAY: &[&str] = &[
    PM_BONDWIRE_PRESETS[0],
    PM_BONDWIRE_PRESETS[1],
    PM_BONDWIRE_PRESETS[2],
    PM_BONDWIRE_PRESETS[4],
    PM_BONDWIRE_PRESETS[5],
    PM_BONDWIRE_PRESETS[6],
    PM_BONDWIRE_PRESETS[7],
];
const MISSION_MULTI: &[&str] = &[MISSION_MODES[0]];
const MISSION_LUT: &[&str] = &[MISSION_MODES[1]];
const LUT_AGING: &[&str] = &[LUT_HISTOGRAM_LAWS[1]];
const LUT_SN: &[&str] = &[LUT_HISTOGRAM_LAWS[2]];
const PM_SLD_NL: &[&str] = &[PM_SOLDER_MODELS[0], PM_SOLDER_MODELS[1]];
const PM_SLD_GEOM: &[&str] = &[PM_SOLDER_MODELS[2], PM_SOLDER_MODELS[3], PM_SOLDER_MODELS[4]];
const PM_SLD_DARV: &[&str] = &[PM_SOLDER_MODELS[3], PM_SOLDER_MODELS[4]];
const PM_DBC_CUSTOM: &[&str] = &[PM_DBC_PRESETS[3]];
const SEMI_TDDB: &[&str] = &[SEMI_MODELS[0], SEMI_MODELS[1], SEMI_MODELS[2]];
const SEMI_TDDB_E: &[&str] = &[SEMI_MODELS[0]];
const SEMI_TDDB_INVE: &[&str] = &[SEMI_MODELS[1]];
const SEMI_TDDB_V: &[&str] = &[SEMI_MODELS[2]];
const SEMI_EM: &[&str] = &[SEMI_MODELS[3]];
const SEMI_BTI: &[&str] = &[SEMI_MODELS[4]];
const SEMI_HCI: &[&str] = &[SEMI_MODELS[5]];
const SEMI_CR: &[&str] = &[SEMI_MODELS[6]];
const CAP_CUSTOM: &[&str] = &[CAP_PRESETS[2]];
const CAP_FILM_OR_CUSTOM: &[&str] = &[CAP_PRESETS[1], CAP_PRESETS[2]];
const CREEP_CUSTOM_ALLOY: &[&str] = &[CREEP_ALLOYS[3]];
const CRACK_WALKER: &[&str] = &[CRACK_LAWS[1]];
const CRACK_CUSTOM_Y: &[&str] = &[CRACK_GEOMS[4]];
const GEAR_CUSTOM: &[&str] = &[GEAR_PRESETS[2]];
const WEAR_ARCHARD: &[&str] = &[WEAR_MODELS[0]];
const WEAR_CAV: &[&str] = &[WEAR_MODELS[1]];

fn meas(label: &'static str, help: &'static str) -> ParamDef {
    text("meas", label, "Signals", "").help(help)
}

fn t_skip() -> ParamDef {
    num("t_skip", "Ignore until", "Signals", "s", 0.0)
        .help("Start-up transient: samples before this time are not evaluated.")
}

fn t_unit() -> ParamDef {
    choice("t_unit", "Temperature unit of the channel", "Signals", T_UNITS, T_UNITS[0])
        .help("Auto reads the unit of the channel (K or °C).")
}

fn def(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    chrono: &'static str,
    description: &'static str,
    params: Vec<ParamDef>,
) -> CompDef {
    CompDef {
        kind,
        name,
        dim: Dim::D0,
        cat: Cat::Analysis,
        also: &[Dim::D3],
        icon,
        chrono,
        description,
        interfaces: vec![],
        params,
    }
}

fn fatigue_params() -> Vec<ParamDef> {
    let mut v = vec![
        meas("Stress channel", "Result channel 'Component | channel' holding the stress or a load that is proportional to it (a spring force, a section moment, a voltage standing for it ...), see 'Stress per channel unit'."),
        num("scale", "Stress per channel unit", "Signals", "Pa/unit", 1.0).help("Stress [Pa] = scale · channel + offset. For a cantilever loaded by the force F at the tip: scale = L·c/I (root bending stress per unit force)."),
        num("offset", "Constant stress offset", "Signals", "Pa", 0.0).help("A static (residual or preload) stress added to the channel; it acts as a mean stress in the rainflow and strain-life methods."),
        t_skip(),
        choice("method", "Method", "Method", METHODS, METHODS[0]).help("Rainflow + S-N counts time-history cycles against a Basquin curve. Strain-Life (LCF) applies Coffin-Manson-Basquin with Ramberg-Osgood plasticity and Neuber notch correction. Spectral methods and Steinberg evaluate stationary random vibration via Welch PSD."),
        num("gate", "Rainflow gate", "Method", "Pa", 0.0).when("method", RAINFLOW_OR_LCF).help("Reversals smaller than this are not counted (hysteresis filter)."),
        choice("sn_source", "S-N curve from", "S-N curve", SN_SOURCES, SN_SOURCES[0]).when("method", SN_METHODS).help("Source of the Basquin S-N curve: direct Basquin constants (σf', b), two stress-life points (S1 at N1, S2 at N2), or a material from the project / built-in library."),
        num("sf", "Fatigue strength coefficient σf'", "S-N curve", "Pa", 900e6).when("sn_source", SRC_BASQUIN).help("Basquin: σa = σf'·(2N)^b (amplitude, N cycles). Also used by Strain-Life (LCF)."),
        num("b", "Fatigue strength exponent b", "S-N curve", "-", -0.09).when("sn_source", SRC_BASQUIN).help("Negative; -0.05 ... -0.12 for metals. Also used by Strain-Life (LCF)."),
        num("s1", "Amplitude S1", "S-N curve", "Pa", 450e6).when("sn_source", SRC_TWO).help("First stress amplitude point S1 [Pa] on the log-log S-N line (must be positive and differ from S2)."),
        num("n1", "Cycles N1", "S-N curve", "-", 1e3).when("sn_source", SRC_TWO).help("Cycle count N1 [-] corresponding to stress amplitude S1 (typically 10^3 for low-cycle knee)."),
        num("s2", "Amplitude S2", "S-N curve", "Pa", 200e6).when("sn_source", SRC_TWO).help("Second stress amplitude point S2 [Pa] on the log-log S-N line (typically lower than S1 at higher cycle count N2)."),
        num("n2", "Cycles N2", "S-N curve", "-", 1e6).when("sn_source", SRC_TWO).help("Cycle count N2 [-] corresponding to stress amplitude S2 (typically 10^6–10^7; must differ from N1)."),
        text("material", "Material (E1 library id)", "S-N curve", "steel_s355").when("sn_source", SRC_MAT).help("Id or name of a material of the project library or of the built-in library (steel_s355, al_6061_t6, ti_6al_4v, ...)."),
        num("su", "Ultimate strength S_u", "S-N curve", "Pa", 510e6).when("sn_source", SRC_BASQUIN).help("Needed by the Goodman and Gerber corrections."),
        num("sy", "Yield strength S_y", "S-N curve", "Pa", 355e6).when("sn_source", SRC_BASQUIN).help("Needed by the Soderberg correction."),
        num("se", "Endurance limit S_e", "S-N curve", "Pa", 0.0).when("sn_source", SRC_BASQUIN).help("Fully reversed amplitude of the specimen below which cycles are not damaging (see 'Below the endurance limit'). 0: no limit."),
        choice("below_limit", "Below the endurance limit", "S-N curve", BELOW, BELOW[0]).when("method", SN_METHODS).help("Treatment of stress amplitudes below the endurance limit S_e."),
        choice("mean_corr", "Mean stress correction", "Mean stress and derating", MEAN_RULES, MEAN_RULES[0]).when("method", SN_METHODS).help("Fully reversed amplitude equivalent to (σa, σm): Goodman, Gerber, Soderberg, Morrow, Walker."),
        num("walker_gamma", "Walker exponent γ", "Mean stress and derating", "-", 0.5).when("mean_corr", WALKER).help("Walker mean-stress sensitivity exponent γ in [0, 1] for σ_eq = σ_max^(1−γ)·σ_a^γ."),
        num("k_surface", "Marin surface factor k_a", "Mean stress and derating", "-", 1.0).when("method", SN_METHODS).help("Marin surface finish derating factor k_a in (0, 1]."),
        num("k_size", "Marin size factor k_b", "Mean stress and derating", "-", 1.0).when("method", SN_METHODS).help("Marin size derating factor k_b in (0, 1]."),
        num("k_load", "Marin load factor k_c", "Mean stress and derating", "-", 1.0).when("method", SN_METHODS).help("Bending 1, axial 0.85, torsion 0.59."),
        num("k_temp", "Marin temperature factor k_d", "Mean stress and derating", "-", 1.0).when("method", SN_METHODS).help("Marin operating temperature derating factor k_d > 0."),
        num("k_rel", "Marin reliability factor k_e", "Mean stress and derating", "-", 1.0).when("method", SN_METHODS).help("90 %: 0.897, 99 %: 0.814 (Shigley)."),
        num("k_misc", "Marin miscellaneous factor k_f", "Mean stress and derating", "-", 1.0).when("method", SN_METHODS).help("Marin miscellaneous derating factor k_f > 0."),
        // Strain-Life (LCF) parameters
        num("e_mod", "Young's modulus E", "Strain-Life (LCF)", "Pa", 205e9).when("method", LCF_ONLY).help("Elastic modulus E [Pa] used in the elastic strain term σf'/E·(2N)^b and Neuber notch rule."),
        num("ef", "Fatigue ductility coefficient εf'", "Strain-Life (LCF)", "-", 0.45).when("method", LCF_ONLY).help("Coffin-Manson plastic strain ductility coefficient εf' [-] (typically 0.3–1.0 for ductile steels)."),
        num("c_exp", "Fatigue ductility exponent c", "Strain-Life (LCF)", "-", -0.58).when("method", LCF_ONLY).help("Coffin-Manson plastic strain exponent c < 0 (typically −0.5 to −0.7)."),
        num("k_prime", "Cyclic strength coefficient K'", "Strain-Life (LCF)", "Pa", 1200e6).when("method", LCF_ONLY).help("Ramberg-Osgood cyclic strength coefficient K' [Pa] in εa = σa/E + (σa/K')^(1/n')."),
        num("n_prime", "Cyclic hardening exponent n'", "Strain-Life (LCF)", "-", 0.15).when("method", LCF_ONLY).help("Ramberg-Osgood cyclic strain-hardening exponent n' (typically 0.10–0.20)."),
        num("kt_notch", "Notch concentration factor K_t", "Strain-Life (LCF)", "-", 1.0).when("method", LCF_ONLY).help("Elastic stress concentration factor K_t >= 1 converting nominal stress to local notch stress-strain via Neuber's rule σ·ε = (K_t·S)²/E."),
        choice("lcf_mean_corr", "LCF mean-stress rule", "Strain-Life (LCF)", LCF_MEAN_RULES, LCF_MEAN_RULES[1]).when("method", LCF_ONLY).help("Mean-stress correction for strain-life: None, Morrow (elastic term shifted by σm), or Smith-Watson-Topper (σ_max·ε_a)."),
        // Spectral / Steinberg
        int("psd_segments", "PSD segments", "Spectral", 8).when("method", SPECTRAL).help("Welch averaging: number of 50 % overlapping Hann segments."),
        num("f_min", "Band start", "Spectral", "Hz", 0.0).when("method", SPECTRAL).help("Lower frequency bound [Hz] for integrating Welch PSD spectral moments."),
        num("f_max", "Band end (0: up to Nyquist)", "Spectral", "Hz", 0.0).when("method", SPECTRAL).help("Upper frequency bound [Hz] for integrating Welch PSD spectral moments."),
        num("st_zallow", "Allowable amplitude Z", "Steinberg", "channel unit", 1e-3).when("method", STEINBERG_ONLY).help("Allowable amplitude Z surviving N_ref cycles in Steinberg 3-band vibration."),
        num("st_nref", "Reference cycles N_ref", "Steinberg", "-", 2e7).when("method", STEINBERG_ONLY).help("Reference cycle count N_ref [-] in Steinberg 3-band law."),
        num("st_b", "Fatigue exponent", "Steinberg", "-", 6.4).when("method", STEINBERG_ONLY).help("N1/N2 = (S2/S1)^b; 6.4 for electronics."),
        num("st_fn", "Natural frequency (0: from the PSD)", "Steinberg", "Hz", 0.0).when("method", STEINBERG_ONLY).help("Dominant zero-crossing / natural frequency f_n [Hz] (0 = compute from Welch PSD)."),
    ];
    v.extend(projection_params(0.50));
    v
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_life_solder` (excluding shared projection params).
    pub struct LifeSolderParams {
        meas: text("Temperature channel", "Signals", "")
            .help("Temperature history of the joint or die attach layer, 'Component | temperature'."),
        t_unit: choice("Temperature unit of the channel", "Signals", T_UNITS, T_UNITS[0])
            .help("Auto reads the unit of the channel (K or °C)."),
        t_skip: num("Ignore until", "Signals", "s", 0.0)
            .help("Start-up transient: samples before this time are not evaluated."),
        preset: choice("Life law", "Life law", SOLDER_PRESETS, SOLDER_PRESETS[1])
            .help("Coffin-Manson / Norris-Landzberg (SnPb, SAC305, custom), Engelmaier cyclic shear strain, or Darveaux inelastic strain-energy density ΔW."),
        n_exp: num("Swing exponent n", "Life law", "-", 2.0)
            .when("preset", NL_N)
            .help("Coffin-Manson / Norris-Landzberg temperature-swing exponent n [-]."),
        f_exp: num("Frequency exponent m", "Life law", "-", 0.33)
            .when("preset", NL_CUSTOM)
            .help("Norris-Landzberg cyclic frequency exponent m [-]."),
        ea_k: num("Activation temperature Ea/k", "Life law", "K", 1414.0)
            .when("preset", NL_CUSTOM)
            .help("Arrhenius activation temperature Ea/k_B [K]."),
        n_ref: num("Reference life N_ref", "Reference test", "cycles", 3000.0)
            .when("preset", NL_REF)
            .help("Cycles to failure at the reference thermal-cycling test."),
        dt_ref: num("Reference swing ΔT_ref", "Reference test", "K", 165.0)
            .when("preset", NL_REF)
            .help("-40 to 125 °C: 165 K."),
        f_ref: num("Reference frequency f_ref", "Reference test", "1/day", 24.0)
            .when("preset", NL_REF)
            .help("Cycles per day of the reference test."),
        tmax_ref: num("Reference peak temperature", "Reference test", "K", 398.15)
            .when("preset", NL_REF)
            .help("Maximum cycle temperature Tmax_ref [K] of the reference test (398.15 K = 125 °C)."),
        dnp_mm: num("Distance to neutral point L_D", "Joint geometry", "mm", 5.0)
            .when("preset", ENG_OR_DARV)
            .help("Half-diagonal distance from neutral center to corner joint [mm] for Engelmaier / Darveaux."),
        delta_cte_ppm: num("CTE mismatch Δα", "Joint geometry", "ppm/K", 13.0)
            .when("preset", ENG_OR_DARV)
            .help("Absolute CTE mismatch |α_sub − α_die| [ppm/K] (e.g. ~13 ppm/K for Si on FR-4, ~4 ppm/K for SiC on AlN)."),
        solder_thick_mm: num("Solder bondline thickness h_s", "Joint geometry", "mm", 0.10)
            .when("preset", ENG_OR_DARV)
            .help("Solder standoff / bondline thickness h_s [mm]."),
        eng_f: num("Engelmaier non-ideal factor F", "Joint geometry", "-", 1.0)
            .when("preset", ENG_ONLY)
            .help("Empirical factor F in Δγ = F·L_D·Δα·ΔT / h_s (typically 0.7–1.5)."),
        eng_eps_f: num("Fatigue ductility εf'", "Joint geometry", "-", 0.325)
            .when("preset", ENG_ONLY)
            .help("Engelmaier fatigue ductility coefficient εf' (0.325 for SnPb, ~0.25–0.30 for SAC305)."),
        crack_len_mm: num("Crack propagation length a", "Joint geometry", "mm", 2.0)
            .when("preset", DARV_ONLY)
            .help("Characteristic pad / die crack propagation length a [mm] in Darveaux N_α = N_0 + a/(da/dN)."),
        gate: num("Smallest swing counted", "Method", "K", 1.0)
            .help("Rainflow hysteresis gate [K]."),
        cycles_per_day: num("Cycle frequency (0: from the run)", "Method", "1/day", 0.0)
            .help("Frequency in Norris-Landzberg / Engelmaier. 0 infers from the run duration."),
        mission_cycles_per_day: num("Mission frequency override (0: off)", "Method", "1/day", 0.0)
            .help("Explicit field mission cycle frequency [1/day] preventing short transient runs (< 1 h) from inflating f_cyc; overrides cycles_per_day when > 0."),
    }
}

fn solder_params() -> Vec<ParamDef> {
    let mut v = LifeSolderParams::param_defs();
    v.extend(projection_params(0.50));
    v
}

fn bondwire_params() -> Vec<ParamDef> {
    let mut v = vec![
        meas("Junction temperature channel", "Chip or junction temperature, 'Component | temperature'."),
        t_unit(),
        text("i_meas", "Device current channel (optional)", "Signals", "").help("Optional result channel supplying device current I(t) [A]; per-cycle RMS current divided by n_wires drives Bayerer I_foot."),
        t_skip(),
        choice("model", "Life model", "Life law", WIRE_MODELS, WIRE_MODELS[0]).help("LESIT (Held et al. 1997), Bayerer (CIPS 2008) Si IGBT baseline, SiC MOSFET Al-wire stiffness derating (0.35×), or Cu wire / Ag sinter (3×)."),
        num("a", "Technology coefficient A", "LESIT", "-", 3.025e5).when("model", LESIT_ONLY).help("Constant of the LESIT power-cycling fit (Held et al. 1997)."),
        num("alpha", "Swing exponent α", "LESIT", "-", -5.039).when("model", LESIT_ONLY).help("LESIT temperature-swing exponent α [-]."),
        num("ea_ev", "Activation energy", "LESIT", "eV", 0.6172852).when("model", LESIT_ONLY).help("9.89e-20 J = 0.6172852 eV (Held et al. 1997)."),
        boolean("auto_ton", "Auto per-cycle t_on from rainflow", "Bayerer", false).when("model", BAYERER_ALL).help("When enabled, extracts each cycle's heating pulse duration t_on from timed rainflow (clamped to [0.1, 60] s)."),
        num("t_on", "Heating pulse t_on", "Bayerer", "s", 1.0).when("model", BAYERER_ALL).help("Power-on heating pulse duration t_on [s] (> 0) used when auto_ton is off or as fallback."),
        num("i_foot", "Current per bond foot", "Bayerer", "A", 10.0).when("model", BAYERER_ALL).help("Current per bond-wire stitch I [A] (> 0) used when no current channel is wired."),
        int("n_wires", "Parallel bond wires", "Bayerer", 1).when("model", BAYERER_ALL).help("Number of parallel wire-bond stitches sharing device current when 'i_meas' is wired."),
        num("v_class", "Blocking voltage class", "Bayerer", "V", 1200.0).when("model", BAYERER_ALL).help("Semiconductor module blocking voltage rating V [V] (> 0)."),
        num("d_wire", "Bond wire diameter", "Bayerer", "µm", 300.0).when("model", BAYERER_ALL).help("Bond-wire diameter D [µm] (> 0)."),
        num("gate", "Smallest swing counted", "Method", "K", 1.0).help("Rainflow hysteresis gate [K]."),
    ];
    v.extend(projection_params(0.50));
    v
}

fn aging_params() -> Vec<ParamDef> {
    let mut v = vec![
        meas("Temperature channel", "Hot-spot / core temperature of the component, 'Component | temperature'."),
        t_unit(),
        t_skip(),
        choice("model", "Aging law", "Life law", AGING_MODELS, AGING_MODELS[0]).help("Arrhenius, 10 K rule, Electrolytic capacitor, IEC insulation class (A/B/F/H/N) + Simoni voltage stress, Emsley-Stevens transformer cellulose DP decay, Gillen elastomer compression-set, Wagner parabolic high-T oxidation, or LED L70 lumen decay."),
        choice("insul_class", "Insulation thermal class", "Life law", InsulationClass::NAMES, InsulationClass::NAMES[2]).when("model", INSUL_CLASS_ONLY).help("IEC 60085 / IEEE 1 thermal class defining rated hot-spot temperature (Class A 105 °C, B 130 °C, F 155 °C, H 180 °C, N 200 °C)."),
        num("l_ref", "Life at the reference temperature", "Life law", "h", 20000.0).help("Rated thermal lifetime L_ref [h] (> 0) at continuous reference temperature T_ref."),
        num("t_ref_c", "Reference temperature", "Life law", "°C", 105.0).help("Reference hot-spot temperature T_ref [°C] at which L_ref applies."),
        num("ea_ev", "Activation energy", "Life law", "eV", 1.0).when("model", ARRH_LIKE).help("Thermal activation energy E_a [eV] (0.7–1.2 eV polymers; 1.15 eV Kraft cellulose; 0.7–1.0 eV elastomers; 1.2–2.0 eV alloy oxidation; 0.3–0.6 eV LEDs)."),
        num("doubling", "Temperature for halving the life", "Life law", "K", 10.0).when("model", RULE_MODELS).help("Temperature rise ΔT_half [K] that halves thermal life in Montsinger / 10 K rule."),
        num("v_ratio", "Applied / rated voltage or field", "Life law", "-", 1.0).when("model", CAP_OR_SIMONI).help("Ratio E/E_ref or V/V_rated [-] for capacitor or Simoni electro-thermal stress."),
        num("v_exp", "Voltage / field exponent n", "Life law", "-", 0.0).when("model", CAP_OR_SIMONI).help("Voltage endurance exponent n (0: disabled; 3–5 electrolytic; 8–12 polymer insulation)."),
        num("simoni_bt", "Simoni thermo-electric coupling b_T", "Life law", "K", 0.0).when("model", INSUL_CLASS_ONLY).help("Temperature sensitivity b_T [K] of the voltage endurance exponent n(T) = n_0 − b_T·(1/T_ref − 1/T) (0 = separable)."),
        num("dp0", "Initial cellulose DP_0", "Cellulose DP", "-", 1000.0).when("model", CELLULOSE_ONLY).help("Fresh Kraft paper degree of polymerization DP_0 (typically 1000–1200)."),
        num("dp_eol", "End-of-life cellulose DP_eol", "Cellulose DP", "-", 200.0).when("model", CELLULOSE_ONLY).help("End-of-life mechanical tensile limit DP_eol (typically 200)."),
        num("dp_a_per_h", "Pre-exponential factor A", "Cellulose DP", "1/h", 2.0e8).when("model", CELLULOSE_ONLY).help("Emsley-Stevens (1994) pre-exponential factor A [1/h] (2.0e8 dry Kraft; ~2e9 wet Kraft)."),
        num("cs_eol", "Compression-set EOL fraction", "Elastomer", "-", 0.80).when("model", ELASTOMER_ONLY).help("End-of-life elastomer compression-set fraction (default 0.80 = 80% loss of sealing recovery)."),
        num("ox_x0_m", "Initial oxide thickness x_0", "Oxidation", "m", 0.0).when("model", OXIDATION_ONLY).help("Initial oxide scale thickness x_0 [m]."),
        num("ox_xlim_m", "Allowable oxide thickness x_lim", "Oxidation", "m", 1.0e-4).when("model", OXIDATION_ONLY).help("Allowable oxide scale limit x_lim [m] (default 100 µm)."),
        num("ox_kp_ref", "Parabolic rate constant k_p,ref", "Oxidation", "m²/h", 1.0e-12).when("model", OXIDATION_ONLY).help("Wagner parabolic oxidation rate constant k_p [m²/h] at T_ref."),
        num("lumen_eol", "Lumen maintenance EOL fraction", "LED", "-", 0.70).when("model", LED_ONLY).help("End-of-life relative luminous flux fraction (0.70 for L70, 0.80 for L80)."),
    ];
    v.extend(projection_params(0.50));
    v
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_life_bearing` (excluding shared projection params).
    pub struct LifeBearingParams {
        meas: text("Radial load channel", "Signals", "")
            .help("Channel of the radial bearing load, 'Component | channel'."),
        scale: num("Force per channel unit", "Signals", "N/unit", 1.0)
            .help("Scale factor converting radial load channel to force [N]."),
        offset: num("Force offset", "Signals", "N", 0.0)
            .help("Constant radial load offset [N]."),
        ax_meas: text("Axial load channel (optional)", "Signals", "")
            .help("Optional channel supplying axial thrust load F_a."),
        ax_scale: num("Axial force per channel unit", "Signals", "N/unit", 1.0)
            .help("Scale factor [N/unit] for axial load."),
        speed_meas: text("Speed channel (empty: constant speed)", "Signals", "")
            .help("Optional channel supplying rotational speed."),
        speed_scale: num("rpm per channel unit", "Signals", "rpm/unit", 1.0)
            .help("1 for rpm, 9.5493 for rad/s."),
        rpm: num("Constant speed", "Signals", "rpm", 1000.0)
            .help("Constant rotational speed [rpm] when no speed channel is specified."),
        t_skip: num("Ignore until", "Signals", "s", 0.0)
            .help("Start-up transient: samples before this time are not evaluated."),
        bearing_type("type"): choice("Bearing type", "Bearing", BEARING_KINDS, BEARING_KINDS[0])
            .help("Life exponent p = 3 for ball, 10/3 for roller bearings."),
        c_dyn: num("Basic dynamic load rating C", "Bearing", "N", 50000.0)
            .help("Rated load for 10^6 revolutions at 90 % reliability."),
        x_fac: num("Radial factor X", "Bearing", "-", 1.0)
            .help("P = X·Fr + Y·Fa."),
        y_fac: num("Axial factor Y", "Bearing", "-", 0.0)
            .help("Axial load factor Y [-] in P = X·Fr + Y·Fa."),
        life_mod: choice("Life", "Modified life", LIFE_MODS, LIFE_MODS[0])
            .help("Basic rating life L10 or Modified life L10m = a1·a_life·L10."),
        reliability: num("Reliability", "Modified life", "%", 90.0)
            .when("life_mod", MODIFIED)
            .help("Survival probability [%] for Weibull a1 factor."),
        weibull_e: num("Weibull slope e", "Modified life", "-", 1.5)
            .when("life_mod", MODIFIED)
            .help("Weibull slope e of bearing life distribution."),
        a1_user: num("Reliability factor a1 (0: from the reliability)", "Modified life", "-", 0.0)
            .when("life_mod", MODIFIED)
            .help("Direct a1 override (> 0 replaces Weibull a1)."),
        a_life: num("Life modification factor a_life", "Modified life", "-", 1.0)
            .when("life_mod", MODIFIED)
            .help("User-supplied life modification factor a_life (1 = none)."),
        aging_feedback: boolean("Wear clearance feedback", "Feedback", false)
            .help("Push accumulated wear clearance Δc [m] back into the monitored bearing during transient runs (default off)."),
        time_accel: num("Wear time acceleration", "Feedback", "-", 1.0)
            .when("aging_feedback", &["true"])
            .help("Time acceleration multiplier scaling effective wear step Δt_eff = time_accel · Δt (1.0 = real time)."),
        clearance_at_l10: num("Radial clearance growth at L10", "Feedback", "m", 50.0e-6)
            .when("aging_feedback", &["true"])
            .help("Radial clearance increase [m] at accumulated fatigue damage D = 1.0 (Δc = clearance_at_l10 · D)."),
        target_comp: text("Target bearing (empty: from load channel)", "Feedback", "")
            .when("aging_feedback", &["true"])
            .help("Optional name of the bearing component to update; when empty, inferred from the radial load channel component."),
    }
}

fn bearing_params() -> Vec<ParamDef> {
    let mut v = LifeBearingParams::param_defs();
    v.extend(projection_params(0.10));
    v
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_life_battery` (excluding shared projection params).
    pub struct LifeBatteryParams {
        meas: text("Current channel", "Signals", "")
            .help("Cell or pack current [A], 'Component | channel' (discharge positive for SOC & Li-plating tracking)."),
        t_skip: num("Ignore until", "Signals", "s", 0.0)
            .help("Start-up transient: samples before this time are not evaluated."),
        t_meas: text("Temperature channel (optional)", "Signals", "")
            .help("Optional channel supplying cell temperature."),
        t_unit: choice("Temperature unit of the channel", "Signals", T_UNITS, T_UNITS[0])
            .help("Auto reads the unit of the channel (K or °C)."),
        t_cell: num("Cell temperature without a channel", "Signals", "°C", 25.0)
            .help("Constant cell temperature [°C] when no temperature channel is given."),
        v_meas: text("Voltage channel (optional)", "Signals", "")
            .help("Optional channel supplying cell terminal voltage [V]."),
        v_cal: num("Cell voltage without a channel", "Signals", "V", 3.7)
            .help("Storage / mean voltage [V] when no voltage channel is given."),
        chemistry: choice("Cell chemistry model", "Cell", BATTERY_CHEMISTRIES, BATTERY_CHEMISTRIES[0])
            .help("LiFePO4 (Wang 2011 cycle + Schmalstieg calendar) or NMC/NCA (Schmalstieg 2014 DOD-weighted cycle + internal resistance rise ΔR0/R0)."),
        cap_ah: num("Nominal capacity", "Cell", "Ah", 2.3)
            .help("Nominal fresh cell or pack capacity [Ah] (> 0)."),
        soc0: num("Initial state of charge SOC_0", "Cell", "-", 0.80)
            .help("Initial SOC in [0, 1] used to integrate SOC(t) for rainflow DOD swing calculation."),
        eol: num("End of life: capacity loss", "Cell", "%", 20.0)
            .help("End-of-life capacity fade threshold [%] (> 0; 20 % = 80 % SOH)."),
        calendar: boolean("Calendar fade", "Cell", true)
            .help("Include time- and voltage-dependent calendar fade alongside cycle fade."),
        cycle_scale: num("Cycle fade scale", "Calibration", "-", 1.0)
            .help("Dimensionless multiplier scaling cycle capacity fade."),
        cal_scale: num("Calendar fade scale", "Calibration", "-", 1.0)
            .help("Dimensionless multiplier scaling calendar fade."),
        aging_feedback: boolean("Aging feedback to battery", "Feedback", false)
            .help("Push live capacity fade (capacity_scale) and internal resistance growth (r_scale) back into the monitored el_battery each step during transient runs (default off)."),
        time_accel: num("Aging time acceleration", "Feedback", "-", 1.0)
            .when("aging_feedback", &["true"])
            .help("Time acceleration multiplier scaling effective aging step Δt_eff = time_accel · Δt for cycle and calendar fade (1.0 = real time)."),
        target_comp: text("Target battery (empty: from current channel)", "Feedback", "")
            .when("aging_feedback", &["true"])
            .help("Optional name of the el_battery component to update; when empty, inferred from the current channel component."),
    }
}

fn battery_params() -> Vec<ParamDef> {
    let mut v = LifeBatteryParams::param_defs();
    v.extend(projection_params(0.50));
    v
}

fn alt_params() -> Vec<ParamDef> {
    let mut v = vec![
        meas("Primary stress / temperature channel", "Elevated-stress temperature channel 'Component | temperature' (or direct stress channel for Inverse Power Law mode)."),
        t_unit(),
        text("stress_meas", "Secondary stress channel (optional)", "Signals", "").help("Optional voltage, current, or mechanical stress channel 'Component | channel' for Inverse Power Law or Combined Eyring/Arrhenius+IPL."),
        num("stress_scale", "Stress channel scale", "Signals", "-", 1.0).when("model", ALT_STRESS).help("Multiplier applied to the stress channel before computing (S_stress / S_use)^n."),
        num("stress_const", "Constant stress (if no channel)", "Signals", "-", 1.0).when("model", ALT_STRESS).help("Constant stress value used when 'stress_meas' is empty."),
        text("rh_meas", "Relative humidity channel (optional)", "Signals", "").help("Optional relative humidity channel [%] for Peck or Combined ALT models."),
        num("rh_const", "Constant stress RH (if no channel)", "Signals", "%", 85.0).when("model", ALT_RH).help("Elevated test relative humidity [%] when 'rh_meas' is empty (e.g. 85% for 85/85 HAST/THB)."),
        t_skip(),
        choice("model", "Acceleration model", "Acceleration law", ALT_MODELS, ALT_MODELS[0]).help("Physics-based ALT acceleration factor law: Arrhenius, Peck T+RH, Norris-Landzberg thermal cycling, Inverse Power Law, or Combined Arrhenius + IPL / Eyring."),
        num("t_use_c", "Field use temperature T_use", "Acceleration law", "°C", 55.0).when("model", ALT_TEMP).help("Nominal field operating temperature T_use [°C]."),
        num("ea_ev", "Activation energy E_a", "Acceleration law", "eV", 0.70).when("model", ALT_TEMP).help("Arrhenius activation energy E_a [eV] (typically 0.5–1.0 eV for electronics/polymers)."),
        num("eyring_alpha", "Eyring temperature exponent α_T", "Acceleration law", "-", 0.0).when("model", ALT_EYRING).help("Pre-exponential factor (T_stress/T_use)^α_T (0 = Arrhenius + IPL, 1 = Eyring)."),
        num("stress_use", "Field use stress S_use", "Acceleration law", "-", 1.0).when("model", ALT_STRESS).help("Nominal field voltage, current, or mechanical stress S_use (same unit as scaled stress channel)."),
        num("stress_exp", "Stress power exponent n_s", "Acceleration law", "-", 4.0).when("model", ALT_STRESS).help("Inverse Power Law exponent n_s in (S_stress / S_use)^n_s."),
        num("rh_use", "Field use relative humidity", "Acceleration law", "%", 50.0).when("model", ALT_RH).help("Nominal field relative humidity RH_use [%]."),
        num("rh_exp", "Humidity exponent n_rh", "Acceleration law", "-", 2.66).when("model", ALT_RH).help("Peck humidity exponent n_rh (2.66–3.0 for epoxy/film encapsulation; 0 disables RH term)."),
        num("gate", "Rainflow gate", "Thermal cycling AF", "K", 1.0).when("model", ALT_NL).help("Rainflow hysteresis gate [K] for Norris-Landzberg thermal-cycling AF."),
        num("dt_use", "Field use temperature swing ΔT_use", "Thermal cycling AF", "K", 40.0).when("model", ALT_NL).help("Nominal field temperature swing ΔT_use [K]."),
        num("f_use_cpd", "Field use cycle frequency", "Thermal cycling AF", "1/day", 2.0).when("model", ALT_NL).help("Field thermal cycle rate [cycles/day]."),
        num("f_stress_cpd", "Test cycle frequency (0: from run)", "Thermal cycling AF", "1/day", 0.0).when("model", ALT_NL).help("Accelerated test thermal cycle rate [cycles/day] (0 infers from run)."),
        num("tmax_use_c", "Field peak temperature T_max,use", "Thermal cycling AF", "°C", 85.0).when("model", ALT_NL).help("Nominal field maximum cycle temperature [°C]."),
        num("nl_n", "Norris-Landzberg swing exponent n", "Thermal cycling AF", "-", 2.65).when("model", ALT_NL).help("Coffin-Manson / Norris-Landzberg swing exponent n."),
        num("nl_m", "Norris-Landzberg frequency exponent m", "Thermal cycling AF", "-", 0.136).when("model", ALT_NL).help("Norris-Landzberg frequency exponent m."),
        num("nl_ea_k", "Norris-Landzberg Ea/k", "Thermal cycling AF", "K", 2185.0).when("model", ALT_NL).help("Norris-Landzberg activation temperature Ea/k_B [K]."),
        int("sample_size", "ALT sample size n", "Test sizing (zero-failure)", 10).help("Number of units tested simultaneously without failure in Lipson-Sheth / Weibull chi-squared sizing."),
        num("confidence", "Confidence level C", "Test sizing (zero-failure)", "-", 0.90).help("Statistical confidence level C in (0, 1) (e.g. 0.90 for 90% confidence)."),
        num("target_b10_h", "Target B10 field life (0: off)", "Test sizing (zero-failure)", "h", 0.0).help("Target field B10 life [h] (> 0 computes required zero-failure ALT test duration per unit)."),
        num("test_duration_h", "Planned ALT test duration (0: use run span)", "Test sizing (zero-failure)", "h", 0.0).help("Planned accelerated test bench duration [h] per unit to project demonstrated B10 field life (0 uses simulated run duration)."),
    ];
    v.extend(projection_params(0.50));
    v
}

fn power_module_params() -> Vec<ParamDef> {
    let mut v = vec![
        meas("Junction temperature T_j channel", "Semiconductor junction temperature channel 'Component | temperature'."),
        t_unit(),
        text("t_c_meas", "Case / baseplate temperature T_c (optional)", "Signals", "").help("Optional case or baseplate temperature channel for DBC delamination; if empty, estimated as tc_swing_frac of T_j swing."),
        num("tc_swing_frac", "Estimated T_c / T_j swing ratio", "Signals", "-", 0.45).help("Fraction of junction temperature swing seen by the DBC/baseplate when 't_c_meas' is empty."),
        text("i_meas", "Device current channel (optional)", "Signals", "").help("Optional device current channel I(t) [A] providing live per-cycle RMS current per bond foot (I_rms / n_wires)."),
        text("v_dc_meas", "DC bus voltage channel (optional)", "Signals", "").help("Optional DC bus voltage channel V_dc(t) [V] logged alongside module reliability."),
        t_skip(),
        num("gate", "Rainflow gate", "Signals", "K", 1.0).help("Temperature hysteresis gate [K] for timed rainflow counting."),
        choice("bw_preset", "Package / interconnect preset", "Bond-wire", PM_BONDWIRE_PRESETS, PM_BONDWIRE_PRESETS[0]).help("Power module package interconnect technology: Si IGBT Al wire (CIPS 08), SiC MOSFET Al wire (0.35×), Cu wire / Ag sinter (3×), Double-Sided Cooling sintered Cu clip (DSC, 5× + 0.75× DBC peel), Press-Pack bondwire- & solder-free pressure contact (8×, β = 4), LESIT, Custom, or User preset."),
        boolean("auto_ton", "Auto per-cycle t_on from timed rainflow", "Bond-wire", true).when("bw_preset", PM_BW_BAY).help("Extract per-cycle heating pulse duration t_on from timed rainflow (clamped to [0.1, 60] s)."),
        num("t_on", "Fallback heating pulse t_on", "Bond-wire", "s", 1.0).when("bw_preset", PM_BW_BAY).help("Heating pulse duration t_on [s] when auto_ton is disabled or as fallback."),
        num("i_foot", "Fallback current per bond foot", "Bond-wire", "A", 12.0).when("bw_preset", PM_BW_BAY).help("Stitch current I_foot [A] when 'i_meas' is empty."),
        int("n_wires", "Parallel bond wires per die", "Bond-wire", 6).when("bw_preset", PM_BW_BAY).help("Number of parallel wire-bond stitches sharing device current."),
        num("v_class", "Blocking voltage class", "Bond-wire", "V", 1200.0).when("bw_preset", PM_BW_BAY).help("Module blocking voltage class V [V]."),
        num("d_wire", "Bond wire diameter", "Bond-wire", "µm", 300.0).when("bw_preset", PM_BW_BAY).help("Bond-wire diameter D [µm]."),
        num("k_tech", "Custom technology factor K_tech", "Bond-wire", "-", 1.0).when("bw_preset", PM_BW_CUSTOM).help("Multiplier on Bayerer CIPS 2008 life (1.0 = Si IGBT, 0.35 = SiC Al wire, 3.0 = Cu/Ag sinter)."),
        choice("solder_model", "Die-attach solder model", "Solder fatigue", PM_SOLDER_MODELS, PM_SOLDER_MODELS[0]).help("Solder thermal-cycling model: Norris-Landzberg (SAC305 / SnPb), Engelmaier shear-strain, or Darveaux ΔW."),
        num("cycles_per_day", "Mission thermal cycles/day (0: from run)", "Solder fatigue", "1/day", 24.0).help("Thermal-cycling frequency [1/day] for Norris-Landzberg / Engelmaier (set explicitly for short runs)."),
        num("solder_n_ref", "Reference solder life N_ref", "Solder fatigue", "cycles", 3000.0).when("solder_model", PM_SLD_NL).help("Reference solder test life N_ref at ΔT_ref, 24/day, 125 °C."),
        num("solder_dt_ref", "Reference solder swing ΔT_ref", "Solder fatigue", "K", 165.0).when("solder_model", PM_SLD_NL).help("Reference thermal-cycling swing ΔT_ref [K]."),
        num("solder_dnp_mm", "Die half-diagonal DNP", "Solder fatigue", "mm", 4.5).when("solder_model", PM_SLD_GEOM).help("Distance to neutral point L_D [mm] of die-attach layer."),
        num("solder_d_cte_ppm", "Die/DBC CTE mismatch Δα", "Solder fatigue", "ppm/K", 4.5).when("solder_model", PM_SLD_GEOM).help("CTE mismatch |α_sub − α_die| [ppm/K] (e.g. ~3–5 ppm/K for Si/SiC on AlN/Si3N4 DBC)."),
        num("solder_thick_mm", "Solder bondline thickness", "Solder fatigue", "mm", 0.08).when("solder_model", PM_SLD_GEOM).help("Die-attach solder thickness h_s [mm]."),
        num("solder_crack_mm", "Solder crack length a", "Solder fatigue", "mm", 2.0).when("solder_model", PM_SLD_DARV).help("Characteristic delamination length a [mm] for Darveaux propagation."),
        choice("dbc_preset", "DBC / AMB ceramic substrate", "DBC delamination", PM_DBC_PRESETS, PM_DBC_PRESETS[2]).help("Ceramic substrate delamination endurance: Al2O3 DBC (1500 cyc @ 100 K), AlN DBC (3000 cyc), Si3N4 AMB (25000 cyc), or Custom."),
        num("dbc_n_ref", "DBC reference life N_ref", "DBC delamination", "cycles", 3000.0).when("dbc_preset", PM_DBC_CUSTOM).help("Cycles to delamination at ΔT_ref."),
        num("dbc_dt_ref", "DBC reference swing ΔT_ref", "DBC delamination", "K", 100.0).when("dbc_preset", PM_DBC_CUSTOM).help("Reference substrate swing ΔT_ref [K]."),
        num("dbc_exp", "DBC Coffin-Manson exponent", "DBC delamination", "-", 3.5).when("dbc_preset", PM_DBC_CUSTOM).help("Substrate delamination exponent m_dbc."),
    ];
    v.extend(projection_params(0.50));
    v
}

fn semiconductor_params() -> Vec<ParamDef> {
    let mut v = vec![
        meas("Junction temperature T_j channel", "Die junction temperature channel 'Component | temperature'."),
        t_unit(),
        text("v_meas", "Bias voltage channel (optional)", "Signals", "").help("Optional voltage channel: V_gs for TDDB / NBTI-PBTI, V_ds for HCI, or V_dc for Cosmic-Ray FIT."),
        num("v_scale", "Voltage channel scale", "Signals", "-", 1.0).help("Multiplier applied to 'v_meas' [V/unit]."),
        num("v_const", "Constant bias voltage (if no channel)", "Signals", "V", 15.0).help("Constant bias voltage [V] used when 'v_meas' is empty."),
        text("i_meas", "Current channel (optional)", "Signals", "").help("Optional current channel: interconnect current I(t) [A] for Black EM or drain current I_d(t) [A] for HCI."),
        num("i_scale", "Current channel scale", "Signals", "-", 1.0).help("Multiplier applied to 'i_meas' [A/unit]."),
        num("i_const", "Constant current (if no channel)", "Signals", "A", 1.0).help("Constant current [A] used when 'i_meas' is empty."),
        t_skip(),
        choice("model", "Wear-out mechanism", "Mechanism", SEMI_MODELS, SEMI_MODELS[0]).help("Die-level wear-out law: TDDB (E, 1/E, or V model), Black Electromigration + Blech check, NBTI/PBTI R-D, Hot-Carrier Injection, or Cosmic-Ray FIT."),
        num("l_ref", "Reference life L_ref", "Reference", "h", 1.0e5).help("Reference wear-out life L_ref [h] at T_ref and reference field/voltage/current."),
        num("t_ref_c", "Reference temperature T_ref", "Reference", "°C", 150.0).help("Reference junction temperature T_ref [°C]."),
        num("ea_ev", "Activation energy E_a", "Reference", "eV", 0.70).help("Thermal activation energy E_a [eV] (TDDB ~0.6–0.9 eV, Al EM 0.7 eV, Cu EM 0.9 eV, BTI ~0.2–0.5 eV, HCI −0.1 eV)."),
        num("t_ox_nm", "Gate oxide thickness t_ox", "TDDB", "nm", 50.0).when("model", SEMI_TDDB).help("Gate dielectric thickness t_ox [nm] (e.g. 40–60 nm for SiC/IGBT power devices, 2–10 nm for CMOS)."),
        num("v_ref", "Reference bias voltage V_ref", "TDDB", "V", 15.0).help("Reference gate or drain voltage V_ref [V] at which L_ref is anchored."),
        num("gamma_e", "Field acceleration γ_E", "TDDB", "cm/MV", 1.5).when("model", SEMI_TDDB_E).help("E-model field acceleration factor γ_E [cm/MV] in exp(−γ_E·(E − E_ref)) (typically 1.0–2.5 cm/MV)."),
        num("g_inv_e", "1/E-model slope G", "TDDB", "MV/cm", 320.0).when("model", SEMI_TDDB_INVE).help("Anode-hole-injection 1/E slope G [MV/cm] (typically 300–350 MV/cm for SiO2)."),
        num("v_exp", "TDDB voltage power exponent n_v", "TDDB", "-", 15.0).when("model", SEMI_TDDB_V).help("Power-law voltage exponent n_v in (V_ref / V)^n_v."),
        num("gate_area_mm2", "Active die / gate area", "TDDB", "mm²", 10.0).help("Active gate-oxide or die blocking area [mm²] for Weibull area scaling or cosmic-ray scaling."),
        num("ref_area_mm2", "Reference area A_ref", "TDDB", "mm²", 10.0).help("Reference test area A_ref [mm²] at which L_ref / FIT_nom was measured."),
        num("line_area_um2", "Interconnect cross-section", "Electromigration", "µm²", 2.0).when("model", SEMI_EM).help("Metal line cross-sectional area [µm²] converting current to J = |I|/A."),
        num("j_ref", "Reference current density J_ref", "Electromigration", "A/m²", 1.0e10).when("model", SEMI_EM).help("Reference current density J_ref [A/m²] (1e10 A/m² = 1e6 A/cm²)."),
        num("em_exp", "Black current exponent n", "Electromigration", "-", 2.0).when("model", SEMI_EM).help("Black's law exponent n (~2.0 for Al, ~1.1 for Cu)."),
        num("line_len_um", "Interconnect length L", "Electromigration", "µm", 100.0).when("model", SEMI_EM).help("Metal segment length [µm] for Blech-length immortality check J·L < (J·L)_crit."),
        num("blech_crit", "Critical Blech product (J·L)_crit", "Electromigration", "A/m", 3.0e5).when("model", SEMI_EM).help("Blech immortality threshold [A/m] (3.0e5 A/m = 3000 A/cm for Al/Cu)."),
        num("bti_a", "BTI pre-factor A_bti", "NBTI / PBTI", "V/(V^γ·h^n)", 0.02).when("model", SEMI_BTI).help("Reaction-diffusion pre-factor A_bti in ΔV_th = A·exp(−Ea/kT)·|V|^γ·f_ac·t^n_t."),
        num("bti_gamma_v", "BTI voltage exponent γ_v", "NBTI / PBTI", "-", 2.5).when("model", SEMI_BTI).help("Voltage acceleration exponent γ_v of threshold shift."),
        num("bti_n_t", "BTI time exponent n_t", "NBTI / PBTI", "-", 0.20).when("model", SEMI_BTI).help("Reaction-diffusion time power exponent n_t (typically 0.16–0.25)."),
        num("bti_dv_eol", "EOL threshold shift ΔV_th,eol", "NBTI / PBTI", "V", 0.10).when("model", SEMI_BTI).help("End-of-life threshold voltage drift limit [V] (typically 50–100 mV)."),
        num("bti_v_on", "Stress gate threshold V_on", "NBTI / PBTI", "V", 1.0).when("model", SEMI_BTI).help("Minimum |V_gs| [V] counted as active BTI stress for AC duty/recovery."),
        num("bti_recovery", "AC dynamic recovery fraction", "NBTI / PBTI", "-", 0.45).when("model", SEMI_BTI).help("Fractional BTI recovery during off-state intervals (0 = pure DC, 0.4–0.6 typical AC)."),
        num("hci_bh", "HCI voltage slope B_h", "Hot-Carrier", "V", 35.0).when("model", SEMI_HCI).help("Lucky-electron exponential slope B_h [V] in exp(B_h·(1/V_ds − 1/V_ref))."),
        num("i_ref", "HCI reference current I_ref", "Hot-Carrier", "A", 1.0).when("model", SEMI_HCI).help("Reference drain current I_ref [A]."),
        num("hci_mi", "HCI current exponent m_I", "Hot-Carrier", "-", 2.5).when("model", SEMI_HCI).help("Drain-current power exponent m_I in (I_ref / I_d)^m_I."),
        num("v_rated", "Rated blocking voltage V_rated", "Cosmic-Ray FIT", "V", 1200.0).when("model", SEMI_CR).help("Device blocking voltage class V_rated [V] for Zeller/Kaminski cosmic-ray rate."),
        num("altitude_m", "Operating altitude", "Cosmic-Ray FIT", "m", 0.0).when("model", SEMI_CR).help("Elevation above sea level [m] scaling atmospheric neutron flux (Ziegler 1996)."),
        num("cr_fit_nom", "Nominal sea-level FIT at 0.67·V_rated", "Cosmic-Ray FIT", "FIT", 10.0).when("model", SEMI_CR).help("Reference failure rate [FIT = failures/10^9 h] at sea level, 25 °C, and 67% rated blocking voltage."),
    ];
    v.extend(projection_params(0.63212));
    v
}

fn capacitor_params() -> Vec<ParamDef> {
    let mut v = vec![
        meas("Ambient / case temperature channel", "Capacitor case or ambient temperature 'Component | temperature'."),
        t_unit(),
        text("v_meas", "DC bus voltage channel (optional)", "Signals", "").help("Optional time-varying DC bus voltage channel V(t) [V]."),
        num("v_scale", "Voltage channel scale", "Signals", "-", 1.0).help("Scale factor applied to 'v_meas'."),
        num("v_op", "Constant operating voltage (if no channel)", "Signals", "V", 600.0).help("Constant DC operating voltage [V] when 'v_meas' is empty."),
        text("i_meas", "Ripple current channel (optional)", "Signals", "").help("Optional capacitor ripple current channel I_rip(t) [A] driving ESR self-heating."),
        num("i_scale", "Current channel scale", "Signals", "-", 1.0).help("Scale factor applied to 'i_meas'."),
        num("i_rms", "Constant RMS ripple current (if no channel)", "Signals", "A", 15.0).help("Constant RMS ripple current [A] when 'i_meas' is empty."),
        t_skip(),
        choice("preset", "Capacitor technology", "Capacitor", CAP_PRESETS, CAP_PRESETS[0]).help("Al-Electrolytic (10 K rule + hotspot + V^−3) or MKP Film (Arrhenius + hotspot + steep V^−8 + Peck RH)."),
        boolean("use_arrhenius", "Use Arrhenius (off: 10 K rule)", "Capacitor", false).when("preset", CAP_CUSTOM).help("Select Arrhenius vs Montsinger 10 K thermal law in Custom mode."),
        num("l_ref", "Rated life L_ref", "Capacitor", "h", 5000.0).help("Rated lifetime L_ref [h] at T_ref and V_rated (e.g. 5000 h @ 105 °C Al-electrolytic; 100 000 h @ 85 °C MKP film)."),
        num("t_ref_c", "Rated upper temperature T_ref", "Capacitor", "°C", 105.0).help("Rated upper category core temperature T_ref [°C] (105 °C electrolytic, 85 °C MKP film)."),
        num("v_rated", "Rated DC voltage V_rated", "Capacitor", "V", 800.0).help("Capacitor rated DC working voltage V_rated [V]."),
        num("v_exp", "Voltage exponent n_v (0: preset default)", "Capacitor", "-", 0.0).help("Voltage stress power exponent n_v in (V_rated/V)^n_v (0 uses preset default: 3.0 Al-Electrolytic, 8.0 MKP Film)."),
        num("ea_ev", "Activation energy E_a", "Capacitor", "eV", 0.85).when("preset", CAP_CUSTOM).help("Arrhenius activation energy E_a [eV] in Custom mode."),
        num("doubling", "Halving interval ΔT_half", "Capacitor", "K", 10.0).when("preset", CAP_CUSTOM).help("10 K rule halving temperature interval [K] in Custom mode."),
        num("esr", "Equivalent series resistance ESR", "Thermal hotspot", "Ω", 0.015).help("Capacitor ESR [Ω] generating internal ripple heat P_esr = I_rms²·ESR."),
        num("r_th_ca", "Core-to-ambient thermal resistance R_th,ca", "Thermal hotspot", "K/W", 5.0).help("Thermal resistance [K/W] from capacitor core to case/ambient sensor."),
        num("tau_th", "Core thermal time constant τ_th (0: steady RMS)", "Thermal hotspot", "s", 10.0).help("First-order thermal lag [s] smoothing instantaneous ripple current (0 uses steady window RMS)."),
        num("rh_pct", "Operating relative humidity", "Humidity (Peck)", "%", 50.0).when("preset", CAP_FILM_OR_CUSTOM).help("Ambient relative humidity [%] for MKP film moisture degradation."),
        num("rh_ref_pct", "Reference relative humidity", "Humidity (Peck)", "%", 50.0).when("preset", CAP_FILM_OR_CUSTOM).help("Reference relative humidity [%] at which L_ref applies."),
        num("rh_exp", "Humidity exponent n_rh (0: off)", "Humidity (Peck)", "-", 0.0).when("preset", CAP_FILM_OR_CUSTOM).help("Peck humidity exponent n_rh (e.g. 2.66 for humid MKP environments; 0 disables)."),
    ];
    v.extend(projection_params(0.10));
    v
}

fn creep_params() -> Vec<ParamDef> {
    let mut v = vec![
        meas("Stress channel", "Applied stress channel 'Component | channel' (scaled to Pa)."),
        num("scale", "Stress per channel unit", "Signals", "Pa/unit", 1.0).help("Stress [Pa] = scale · channel + offset."),
        num("offset", "Constant stress offset", "Signals", "Pa", 0.0).help("Constant static stress offset [Pa]."),
        text("t_meas", "Temperature channel (optional)", "Signals", "").help("Optional temperature channel 'Component | temperature'."),
        t_unit(),
        num("t_const_c", "Constant temperature (if no channel)", "Signals", "°C", 650.0).help("Constant metal temperature [°C] when 't_meas' is empty."),
        t_skip(),
        choice("model", "Creep rupture law", "Creep law", CREEP_MODELS, CREEP_MODELS[0]).help("Larson-Miller Robinson life-fraction D_c = ∫ dt/t_r(σ,T), or Norton-Bailey secondary creep strain + Monkman-Grant rupture."),
        choice("alloy", "Alloy preset", "Creep law", CREEP_ALLOYS, CREEP_ALLOYS[0]).help("Open-literature creep constants for 316 SS, P91 Cr-Mo steel, Inconel-class Ni superalloy, or Custom."),
        num("c_lm", "Larson-Miller constant C_LM", "Custom constants", "-", 20.0).when("alloy", CREEP_CUSTOM_ALLOY).help("Larson-Miller constant C in LMP = T·(C + log10(t_r))."),
        num("lmp_a0", "LMP intercept a_0", "Custom constants", "K", 32700.0).when("alloy", CREEP_CUSTOM_ALLOY).help("Linear fit intercept a_0 in LMP(σ) = a_0 − a_1·log10(σ/MPa)."),
        num("lmp_a1", "LMP slope a_1", "Custom constants", "K", 5600.0).when("alloy", CREEP_CUSTOM_ALLOY).help("Linear fit slope a_1 in LMP(σ) = a_0 − a_1·log10(σ/MPa)."),
        num("norton_a", "Norton coefficient A_c", "Custom constants", "1/(h·MPa^n)", 5.2e2).when("alloy", CREEP_CUSTOM_ALLOY).help("Norton secondary creep pre-factor A_c."),
        num("norton_n", "Norton stress exponent n_c", "Custom constants", "-", 5.5).when("alloy", CREEP_CUSTOM_ALLOY).help("Norton power-law stress exponent n_c."),
        num("norton_q", "Creep activation energy Q_c", "Custom constants", "J/mol", 320e3).when("alloy", CREEP_CUSTOM_ALLOY).help("Creep activation energy Q_c [J/mol]."),
        num("c_mg", "Monkman-Grant constant C_MG", "Custom constants", "-", 0.08).when("alloy", CREEP_CUSTOM_ALLOY).help("Monkman-Grant ductility constant C_MG in t_r = C_MG / ε̇_c."),
        boolean("include_fatigue", "Bilinear creep-fatigue interaction", "Creep-fatigue", false).help("Combine rainflow Basquin fatigue damage D_f with Robinson creep damage D_c via the bilinear interaction diagram."),
        num("sf", "Fatigue strength coefficient σf'", "Creep-fatigue", "Pa", 900e6).help("Basquin σf' [Pa] for creep-fatigue interaction."),
        num("b", "Fatigue strength exponent b", "Creep-fatigue", "-", -0.09).help("Basquin b (< 0) for creep-fatigue interaction."),
        num("cf_df0", "Interaction knee D_f0", "Creep-fatigue", "-", 0.30).help("Fatigue coordinate of bilinear interaction knee (0.3 for austenitic stainless, 0.5 for linear)."),
        num("cf_dc0", "Interaction knee D_c0", "Creep-fatigue", "-", 0.30).help("Creep coordinate of bilinear interaction knee (0.3 for austenitic stainless, 0.5 for linear)."),
    ];
    v.extend(projection_params(0.50));
    v
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_life_crack` (excluding shared projection params).
    pub struct LifeCrackParams {
        meas: text("Stress or ΔK channel", "Signals", "")
            .help("Far-field stress [Pa] or direct stress-intensity channel 'Component | channel'."),
        input_mode: choice("Channel quantity", "Signals", CRACK_INPUTS, CRACK_INPUTS[0])
            .help("Interpret scaled channel as far-field stress [Pa] (computing ΔK = Y·Δσ·√(πa)) or direct ΔK [MPa·√m]."),
        scale: num("Scale per channel unit", "Signals", "-", 1.0)
            .help("Value = scale · channel + offset."),
        offset: num("Constant offset", "Signals", "-", 0.0)
            .help("Constant mean stress [Pa] or K offset [MPa·√m]."),
        t_skip: num("Ignore until", "Signals", "s", 0.0)
            .help("Start-up transient: samples before this time are not evaluated."),
        gate: num("Rainflow gate", "Signals", "-", 0.0)
            .help("Rainflow hysteresis gate in channel units."),
        law: choice("Crack growth law", "LEFM law", CRACK_LAWS, CRACK_LAWS[0])
            .help("Paris-Erdogan, Walker (R-ratio sensitive), or Forman (rapid growth near K_Ic)."),
        c_paris: num("Paris coefficient C", "LEFM law", "m/(cyc·(MPa√m)^m)", 6.9e-12)
            .help("Crack growth pre-factor C [m/cycle / (MPa·√m)^m] (e.g. 6.9e-12 for ferritic steel at m = 3)."),
        m_exp: num("Paris exponent m", "LEFM law", "-", 3.0)
            .help("Crack growth exponent m (typically 2.5–4.0 for metals)."),
        dk_th: num("Threshold ΔK_th", "LEFM law", "MPa·√m", 3.0)
            .help("Fatigue crack growth threshold ΔK_th [MPa·√m]; cycles below ΔK_th cause zero growth."),
        k_ic: num("Fracture toughness K_Ic", "LEFM law", "MPa·√m", 60.0)
            .help("Plane-strain fracture toughness K_Ic [MPa·√m] triggering unstable fracture."),
        walker_gamma: num("Walker exponent γ", "LEFM law", "-", 0.5)
            .when("law", CRACK_WALKER)
            .help("Walker R-ratio exponent γ in [0, 1] for ΔK_eff = ΔK / (1 − R)^(1−γ)."),
        geometry: choice("Crack geometry Y(a/W)", "Geometry", CRACK_GEOMS, CRACK_GEOMS[0])
            .help("Stress-intensity geometry correction factor Y(a/W)."),
        a0_m: num("Initial crack length a_0", "Geometry", "m", 1.0e-3)
            .help("Initial flaw size a_0 [m] (> 0)."),
        a_max_m: num("Maximum crack length a_max", "Geometry", "m", 2.0e-2)
            .help("Geometric crack-length failure limit a_max [m] (> a_0)."),
        width_m: num("Section width W", "Geometry", "m", 5.0e-2)
            .help("Plate / ligament width W [m] for SENT / CCT geometry factors."),
        y_const: num("Custom geometry factor Y", "Geometry", "-", 1.12)
            .when("geometry", CRACK_CUSTOM_Y)
            .help("Constant geometry factor Y when 'Custom constant Y' is selected."),
    }
}

fn crack_params() -> Vec<ParamDef> {
    let mut v = LifeCrackParams::param_defs();
    v.extend(projection_params(0.50));
    v
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_life_gear` (excluding shared projection params).
    pub struct LifeGearParams {
        meas: text("Pinion torque channel", "Signals", "")
            .help("Pinion shaft torque channel [N·m], 'Component | channel'."),
        torque_scale: num("Torque per channel unit", "Signals", "N·m/unit", 1.0)
            .help("Scale factor converting torque channel to N·m."),
        speed_meas: text("Pinion speed channel (optional)", "Signals", "")
            .help("Optional shaft speed channel; leave empty for constant 'rpm'."),
        speed_scale: num("rpm per channel unit", "Signals", "rpm/unit", 1.0)
            .help("1 for rpm, 9.5493 for rad/s."),
        rpm: num("Constant pinion speed", "Signals", "rpm", 1500.0)
            .help("Constant pinion rotational speed [rpm] when no speed channel is given."),
        t_skip: num("Ignore until", "Signals", "s", 0.0)
            .help("Start-up transient: samples before this time are not evaluated."),
        preset: choice("Gear pair geometry", "Gear pair", GEAR_PRESETS, GEAR_PRESETS[0])
            .help("FZG Type-C spur, EV 800 V helical input stage, or Custom involute geometry."),
        z1: int("Pinion teeth z1", "Gear pair", 19)
            .when("preset", GEAR_CUSTOM)
            .help("Number of teeth on pinion."),
        z2: int("Wheel teeth z2", "Gear pair", 71)
            .when("preset", GEAR_CUSTOM)
            .help("Number of teeth on wheel."),
        mn_mm: num("Normal module m_n", "Gear pair", "mm", 2.5)
            .when("preset", GEAR_CUSTOM)
            .help("Normal module m_n [mm]."),
        helix_deg: num("Helix angle β", "Gear pair", "deg", 0.0)
            .when("preset", GEAR_CUSTOM)
            .help("Helix angle β [deg] (0 = spur gear)."),
        face_width_mm: num("Face width b", "Gear pair", "mm", 20.0)
            .when("preset", GEAR_CUSTOM)
            .help("Active face width b [mm]."),
        sigma_fp_mpa: num("Allowable root stress σ_FP", "Gear pair", "MPa", 460.0)
            .when("preset", GEAR_CUSTOM)
            .help("Allowable tooth-root bending stress σ_FP [MPa]."),
        sigma_hp_mpa: num("Allowable contact stress σ_HP", "Gear pair", "MPa", 1500.0)
            .when("preset", GEAR_CUSTOM)
            .help("Allowable Hertzian flank contact stress σ_HP [MPa]."),
        k_a: num("Application factor K_A", "Rating factors", "-", 1.0)
            .help("External overload / application factor K_A >= 1.0."),
        accuracy_grade: int("Accuracy grade", "Rating factors", 5)
            .help("Gear manufacturing accuracy grade (5 = precision ground EV, 7 = standard industrial)."),
        aging_feedback: boolean("Wear clearance feedback", "Feedback", false)
            .help("Push accumulated wear clearance Δc [m] back into the monitored gear/bearing during transient runs (default off)."),
        time_accel: num("Wear time acceleration", "Feedback", "-", 1.0)
            .when("aging_feedback", &["true"])
            .help("Time acceleration multiplier scaling effective wear step Δt_eff = time_accel · Δt (1.0 = real time)."),
        clearance_at_l10: num("Wear clearance growth at D = 1", "Feedback", "m", 50.0e-6)
            .when("aging_feedback", &["true"])
            .help("Clearance/backlash increase [m] at accumulated wear damage D = 1.0."),
        target_comp: text("Target device (empty: from torque channel)", "Feedback", "")
            .when("aging_feedback", &["true"])
            .help("Optional name of the target gear/bearing component to update; when empty, inferred from the torque channel component."),
    }
}

fn gear_params() -> Vec<ParamDef> {
    let mut v = LifeGearParams::param_defs();
    v.extend(projection_params(0.01));
    v
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_life_wear` (excluding shared projection params).
    pub struct LifeWearParams {
        meas: text("Force (Archard) or pressure (Cavitation) channel", "Signals", "")
            .help("Contact normal force [N] for Archard wear, or local static fluid pressure [Pa] for cavitation erosion."),
        scale: num("Scale per channel unit", "Signals", "-", 1.0)
            .help("Value = scale · channel + offset."),
        offset: num("Constant offset", "Signals", "-", 0.0)
            .help("Constant force [N] or pressure [Pa] offset."),
        vel_meas: text("Sliding / flow velocity channel (optional)", "Signals", "")
            .help("Optional sliding speed [m/s] (Archard) or flow velocity [m/s] (Cavitation)."),
        vel_scale: num("Velocity channel scale", "Signals", "m/s/unit", 1.0)
            .help("Scale factor converting velocity channel to m/s."),
        v_const: num("Constant velocity (if no channel)", "Signals", "m/s", 2.0)
            .help("Constant sliding or flow velocity [m/s] when 'vel_meas' is empty."),
        t_meas: text("Fluid temperature channel (optional, cavitation)", "Signals", "")
            .when("model", WEAR_CAV)
            .help("Optional fluid temperature channel computing water vapor pressure p_v(T) via Buck's correlation."),
        t_unit: choice("Temperature unit of the channel", "Signals", T_UNITS, T_UNITS[0])
            .help("Auto reads the unit of the channel (K or °C)."),
        t_skip: num("Ignore until", "Signals", "s", 0.0)
            .help("Start-up transient: samples before this time are not evaluated."),
        model: choice("Wear / erosion law", "Wear law", WEAR_MODELS, WEAR_MODELS[0])
            .help("Archard sliding wear V = (K/H)∫|F_n||v_s|dt or Knapp / Franc-Michel hydraulic cavitation erosion."),
        wear_limit_m: num("Allowable wear / erosion depth h_lim", "Wear law", "m", 1.0e-3)
            .help("End-of-life wear or erosion depth limit h_lim [m] (> 0)."),
        archard_k: num("Archard wear coefficient K", "Archard sliding wear", "-", 1.0e-5)
            .when("model", WEAR_ARCHARD)
            .help("Dimensionless Archard wear coefficient K (1e-7 lubricated, 1e-5 boundary, 1e-3 dry abrasive)."),
        hardness_pa: num("Softer surface hardness H", "Archard sliding wear", "Pa", 2.0e9)
            .when("model", WEAR_ARCHARD)
            .help("Indentation hardness H [Pa] of the wearing surface (~2e9 Pa for 200 HV steel)."),
        contact_area_m2: num("Nominal contact area A", "Archard sliding wear", "m²", 1.0e-4)
            .when("model", WEAR_ARCHARD)
            .help("Nominal sliding contact area A [m²] converting wear volume to wear depth h = V/A."),
        p_vapor_pa: num("Fluid vapor pressure p_v (if no T channel)", "Cavitation erosion", "Pa", 2338.0)
            .when("model", WEAR_CAV)
            .help("Saturation vapor pressure p_v [Pa] (2338 Pa for water at 20 °C)."),
        cav_rate_ref: num("Reference erosion rate ḣ_ref", "Cavitation erosion", "m/s", 1.0e-8)
            .when("model", WEAR_CAV)
            .help("Reference cavitation erosion rate [m/s] at v_ref and Δp_ref (1e-8 m/s = 36 µm/h)."),
        cav_v_ref: num("Reference flow velocity v_ref", "Cavitation erosion", "m/s", 20.0)
            .when("model", WEAR_CAV)
            .help("Reference flow speed v_ref [m/s] in Knapp scaling (v / v_ref)^n."),
        cav_vel_exp: num("Knapp velocity exponent n_cav", "Cavitation erosion", "-", 6.0)
            .when("model", WEAR_CAV)
            .help("Velocity power exponent n_cav (typically 5–7; 6.0 is Knapp's law)."),
        cav_dp_ref: num("Reference collapse underpressure Δp_ref", "Cavitation erosion", "Pa", 1.0e5)
            .when("model", WEAR_CAV)
            .help("Reference underpressure scale Δp_ref [Pa]."),
        aging_feedback: boolean("Wear clearance feedback", "Feedback", false)
            .help("Push accumulated Archard wear depth h(t) [m] back as clearance increase into the monitored bearing/gear during transient runs (default off)."),
        time_accel: num("Wear time acceleration", "Feedback", "-", 1.0)
            .when("aging_feedback", &["true"])
            .help("Time acceleration multiplier scaling effective wear step Δt_eff = time_accel · Δt (1.0 = real time)."),
        target_comp: text("Target bearing/gear (empty: from force channel)", "Feedback", "")
            .when("aging_feedback", &["true"])
            .help("Optional name of the bearing/gear component to update; when empty, inferred from the force channel component."),
    }
}

fn wear_params() -> Vec<ParamDef> {
    let mut v = LifeWearParams::param_defs();
    v.extend(projection_params(0.50));
    v
}

fn mission_params() -> Vec<ParamDef> {
    let mut v = vec![
        choice("mode", "Mission mode", "Mission", MISSION_MODES, MISSION_MODES[0]).help("Multi-case weighted combines a target life monitor across all Case Setup operating regimes (plus inter-case macro thermal swings). LUT duty histogram evaluates a binned duty table directly from ctl_lut1d, ctl_lut2d, or a project TableAsset."),
        text("target_monitor", "Target life monitor name", "Mission", "").when("mode", MISSION_MULTI).help("Name of the ctl_life_* monitor whose per-case annual damage or damage rate is combined across cases (e.g. 'SiC_Module_Life')."),
        choice("weight_mode", "Case weight interpretation", "Mission", MISSION_WEIGHT_MODES, MISSION_WEIGHT_MODES[0]).when("mode", MISSION_MULTI).help("Treat weights as dimensionless fractions (normalized to sum = 1) or directly as annual operating hours [h/yr] spent in each case."),
        text("case_weights", "Inline case weights", "Mission", "").when("mode", MISSION_MULTI).help("Comma-separated weights or annual hours per case (e.g. '0.55, 0.35, 0.10'); used when no lookup-table component or table asset is specified."),
        text("lut_comp", "Lookup table component (ctl_lut1d / ctl_lut2d)", "Lookup Table", "").help("Name of a ctl_lut1d or ctl_lut2d block on the model map supplying case weights (1D case index -> weight, or 2D operating matrix) or duty histogram bins."),
        text("table_name", "Project TableAsset name (optional)", "Lookup Table", "").help("Optional name of a 1D or 2D TableAsset in Project Tables used if 'lut_comp' is empty."),
        text("case_x_param", "Case Setup X-axis parameter (optional)", "Lookup Table", "").when("mode", MISSION_MULTI).help("Optional Case Setup parameter name mapped to LUT axis 1 when sampling a 1D/2D operating matrix by parameter coordinates."),
        text("case_y_param", "Case Setup Y-axis parameter (optional)", "Lookup Table", "").when("mode", MISSION_MULTI).help("Optional Case Setup parameter name mapped to LUT axis 2 when sampling a 2D operating matrix by parameter coordinates."),
        text("t_meas", "Temperature channel for macro swings (optional)", "Inter-Case Swings", "").when("mode", MISSION_MULTI).help("Optional temperature channel 'Component | temperature' sampled across ordered regimes to rainflow-count inter-case macro thermal swings ΔT_{i↔j}."),
        t_unit(),
        num("macro_cycles_per_year", "Macro trips per year (0: off)", "Inter-Case Swings", "1/yr", 0.0).when("mode", MISSION_MULTI).help("Annual repetitions of the ordered regime sequence (e.g. 730 = 2 full thermal trips/day)."),
        text("regime_sequence", "Regime sequence (1-based case indices)", "Inter-Case Swings", "").when("mode", MISSION_MULTI).help("Ordered comma-separated 1-based case sequence (e.g. '1, 2, 3, 2, 1'); empty defaults to 1, 2, ..., N, 1."),
        num("macro_gate", "Macro swing rainflow gate", "Inter-Case Swings", "K", 1.0).when("mode", MISSION_MULTI).help("Minimum inter-regime temperature swing [K] counted."),
        choice("macro_law", "Macro transition wear law", "Inter-Case Swings", MACRO_LAWS, MACRO_LAWS[0]).when("mode", MISSION_MULTI).help("Life law evaluating inter-case macro thermal cycles."),
        num("macro_ton", "Macro heating dwell t_on", "Inter-Case Swings", "s", 60.0).help("Effective heating dwell t_on [s] (clamped to [0.1, 60] s in Bayerer) for macro transitions or 2D thermal histogram."),
        num("macro_i_foot", "Macro current per bond foot", "Inter-Case Swings", "A", 15.0).help("Effective stitch current I_foot [A] for Bayerer macro transitions or 2D thermal histogram."),
        num("macro_v_class", "Blocking voltage class", "Inter-Case Swings", "V", 1200.0).help("Blocking voltage class V [V] for Bayerer macro transitions."),
        num("macro_d_wire", "Bond wire diameter", "Inter-Case Swings", "µm", 300.0).help("Bond wire diameter D [µm] for Bayerer macro transitions."),
        choice("lut_law", "LUT histogram wear law", "LUT Histogram", LUT_HISTOGRAM_LAWS, LUT_HISTOGRAM_LAWS[0]).when("mode", MISSION_LUT).help("Physics model interpreting the 1D or 2D LUT bins as annual damage."),
        num("cm_n_ref", "Coffin-Manson N_ref", "LUT Histogram", "cycles", 1.0e5).help("Reference cycles N_ref at ΔT_ref for Coffin-Manson macro transitions or 1D ΔT LUT histogram."),
        num("cm_dt_ref", "Coffin-Manson ΔT_ref", "LUT Histogram", "K", 60.0).help("Reference temperature swing ΔT_ref [K]."),
        num("cm_exp", "Coffin-Manson exponent n", "LUT Histogram", "-", 4.4).help("Coffin-Manson exponent n in N = N_ref·(ΔT_ref/ΔT)^n."),
        num("aging_l_ref", "Arrhenius reference life L_ref", "LUT Histogram", "h", 20000.0).when("lut_law", LUT_AGING).help("Reference thermal life L_ref [h] at T_ref."),
        num("aging_t_ref_c", "Arrhenius reference temperature T_ref", "LUT Histogram", "°C", 105.0).when("lut_law", LUT_AGING).help("Reference temperature T_ref [°C]."),
        num("aging_ea_ev", "Arrhenius activation energy E_a", "LUT Histogram", "eV", 0.85).when("lut_law", LUT_AGING).help("Activation energy E_a [eV]."),
        num("aging_v_exp", "Voltage exponent n_v (2D T×V table)", "LUT Histogram", "-", 0.0).when("lut_law", LUT_AGING).help("Optional voltage derating exponent n_v for 2D (T_C, V/V_rated) aging histograms."),
        num("sn_sf", "Basquin σf'", "LUT Histogram", "Pa", 900e6).when("lut_law", LUT_SN).help("Fatigue strength coefficient σf' [Pa] for S-N stress histograms."),
        num("sn_b", "Basquin exponent b", "LUT Histogram", "-", -0.09).when("lut_law", LUT_SN).help("Fatigue strength exponent b (< 0)."),
        num("sn_su", "Ultimate strength S_u (Goodman)", "LUT Histogram", "Pa", 510e6).when("lut_law", LUT_SN).help("Ultimate tensile strength S_u [Pa] for 2D (σ_a, σ_m) Goodman stress histograms."),
    ];
    // The combiner works on the damage rates its target monitor projected from its own evaluation window and has no
    // time record of its own, so the window attributes do not apply to it (older files: see `migrate`).
    v.extend(projection_params(0.50).into_iter().filter(|d| !matches!(d.key, "window_mode" | "cycle_period")));
    v
}
/// Component definitions of all life monitors (for `library::build_library`).
pub fn defs() -> Vec<CompDef> {
    vec![
        def(
            "ctl_life_fatigue",
            "Fatigue Monitor (S-N, LCF, spectral)",
            "FAT",
            "Post-processing: ASTM E1049 rainflow + Basquin S-N or Coffin-Manson-Basquin LCF + Palmgren-Miner; Dirlik / narrow band / Tovo-Benasciutti spectral; Steinberg three-band",
            "Fatigue damage and projected operating life of a stress, load or displacement channel at the end of a run. Supports Rainflow + S-N (Goodman, Gerber, Soderberg, Morrow, Walker, Marin factors, endurance limit), Strain-Life LCF (Coffin-Manson-Basquin + Ramberg-Osgood + Neuber notch + Morrow/SWT), spectral Dirlik / narrow-band / Tovo-Benasciutti, and Steinberg 3-band vibration. Emits raw damage, damage rate, operating time/years, Weibull B10/B1 lives, and cycle statistics.",
            fatigue_params(),
        ),
        def(
            "ctl_life_solder",
            "Solder / Die-Attach Fatigue (NL, Engelmaier, Darveaux)",
            "SLD",
            "Post-processing: rainflow of a temperature history + Coffin-Manson / Norris-Landzberg / Engelmaier / Darveaux solder fatigue",
            "Thermal-cycling fatigue of solder joints, BGAs, and die-attach layers from temperature history using Coffin-Manson, Norris-Landzberg (SnPb 1969, SAC305 Pan 2005, custom), Engelmaier (1983) cyclic shear strain, or Darveaux (2000) strain-energy density ΔW crack initiation and propagation.",
            solder_params(),
        ),
        def(
            "ctl_life_bondwire",
            "Bond-Wire / Power Cycling Life (LESIT, Bayerer)",
            "WIRE",
            "Post-processing: timed rainflow of junction temperature + LESIT or Bayerer (CIPS 2008) Si IGBT / SiC / Cu power cycling",
            "Power-cycling life of bond wires and chip interconnects from junction temperature (and optional device current) using LESIT (Held et al. 1997) or Bayerer (CIPS 2008) with per-cycle t_on extraction, live stitch current I/n_wires, and Si IGBT, SiC MOSFET Al-wire, and Cu/Ag-sinter presets.",
            bondwire_params(),
        ),
        def(
            "ctl_life_aging",
            "Thermal Aging (Arrhenius, Insulation, Cellulose, Elastomer, Oxidation, LED)",
            "AGE",
            "Post-processing: thermal/electro-thermal aging integral (Arrhenius, 10 K, IEC insulation classes + Simoni, Emsley-Stevens DP, Gillen elastomer, Wagner oxidation, LED L70)",
            "Time-integrated thermal and electro-thermal aging from temperature history: Arrhenius, Montsinger 10 K rule, voltage-derated capacitor, IEC insulation classes A/B/F/H/N with Simoni stress, Emsley-Stevens transformer Kraft paper DP decay, Gillen elastomer compression-set, Wagner parabolic high-T oxidation, and LED L70 lumen maintenance.",
            aging_params(),
        ),
        def(
            "ctl_life_bearing",
            "Bearing Life (L10 / L10m)",
            "L10",
            "Post-processing: basic and modified rating life of a rolling bearing from load and speed channels",
            "Rolling bearing life of a shaft or gearbox bearing from radial/axial load and speed channels: Lundberg-Palmgren / ISO 281 L10 and modified L10m = a1·a_life·L10 with unified operating-year and Weibull B10/B1 projections.",
            bearing_params(),
        ),
        def(
            "ctl_life_battery",
            "Li-ion Capacity Fade & Plating Risk (LFP, NMC/NCA)",
            "SOH",
            "Post-processing: Li-ion cycle & calendar fade (Wang 2011 LFP; Schmalstieg 2014 NMC/NCA + resistance rise), rainflow DOD, and Li-plating risk",
            "Capacity fade and internal resistance growth of Li-ion cells/packs from current, temperature, and voltage histories using Wang (2011) LiFePO4 or Schmalstieg (2014) NMC/NCA models, rainflow SOC-swing DOD weighting, and cold fast-charge Li-plating risk detection.",
            battery_params(),
        ),
        def(
            "ctl_life_alt",
            "Accelerated Life Testing (ALT AF & Test Sizing)",
            "ALT",
            "Post-processing: Arrhenius, Peck T+RH, Norris-Landzberg, Inverse Power Law, and Eyring-Hallberg-Peck acceleration factors + zero-failure test sizing",
            "Evaluates an elevated-stress simulation against nominal field conditions using Arrhenius, Peck T+RH, Norris-Landzberg thermal cycling, Inverse Power Law, or Combined Eyring/Arrhenius+IPL models. Integrates equivalent field operating time ∫AF(t)dt, projects field B10/B1 life, and computes zero-failure Lipson-Sheth / Weibull chi-squared ALT test duration.",
            alt_params(),
        ),
        def(
            "ctl_life_power_module",
            "Power Module Multi-Mechanism Life (Weibull Competing Risks)",
            "MOD",
            "Post-processing: competing-risks power module reliability (CIPS 08 / SiC / DSC / Press-Pack + NL/Engelmaier/Darveaux solder + DBC/AMB delamination)",
            "Simultaneously evaluates package interconnect fatigue (Bayerer CIPS 08 Si IGBT, SiC MOSFET Al wire, Cu wire / Ag sinter, Double-Sided Cooling sintered Cu clip with 0.75× DBC peel relief, bondwire- & solder-free Press-Pack pressure contact, LESIT, Custom, or User preset), die-attach solder fatigue (Norris-Landzberg / Engelmaier / Darveaux), and DBC/AMB ceramic delamination (Al2O3 / AlN / Si3N4), combining all active mechanisms via a series competing-risks Weibull model.",
            power_module_params(),
        ),
        def(
            "ctl_life_semiconductor",
            "Semiconductor Die Wear-Out (TDDB, EM, BTI, HCI, Cosmic-Ray)",
            "DIE",
            "Post-processing: intrinsic die wear-out (TDDB E / 1/E / V, Black EM + Blech, NBTI/PBTI R-D, HCI, and cosmic-ray FIT)",
            "Die-level semiconductor intrinsic reliability monitor reading junction temperature and optional bias voltage/current channels: gate-oxide TDDB (E, 1/E, and V models with Weibull area scaling), Black electromigration with Blech-length immortality check, NBTI/PBTI reaction-diffusion ΔV_th with AC recovery, Hot-Carrier Injection, and terrestrial cosmic-ray FIT with Ziegler altitude neutron scaling.",
            semiconductor_params(),
        ),
        def(
            "ctl_life_capacitor",
            "DC-Link Capacitor Life (Al-Electrolytic, MKP Film)",
            "CAP",
            "Post-processing: DC-link capacitor lifetime with ESR ripple-current hotspot thermal model, voltage power law, and Peck humidity",
            "DC-link capacitor reliability monitor reading ambient/case temperature, optional DC bus voltage, and optional ripple current. Computes internal ESR Joule self-heating hotspot ΔT_core = I_rms²·ESR·R_th,ca and evaluates Al-Electrolytic (10 K rule + V^−3) or MKP Film (Arrhenius + V^−8 + Peck RH) lifetime with unified B10/B1 projections.",
            capacitor_params(),
        ),
        def(
            "ctl_life_creep",
            "High-Temperature Creep & Creep-Fatigue Life",
            "CRP",
            "Post-processing: Larson-Miller, Norton-Bailey + Monkman-Grant, Robinson life-fraction, and bilinear creep-fatigue interaction",
            "High-temperature structural creep rupture monitor reading stress and temperature channels: integrates Robinson life-fraction D_c = ∫dt/t_r(σ,T) using Larson-Miller or Norton-Bailey + Monkman-Grant (316 SS, P91, Inconel-class presets or custom), tracks accumulated creep strain, and optionally evaluates bilinear creep-fatigue interaction.",
            creep_params(),
        ),
        def(
            "ctl_life_crack",
            "Fracture Mechanics Crack Growth (Paris, Walker, Forman)",
            "CRK",
            "Post-processing: LEFM cycle-by-cycle fatigue crack growth (Paris-Erdogan, Walker, Forman) with Y(a/W) geometry factor",
            "Linear-elastic fracture mechanics fatigue crack propagation monitor reading rainflow-counted stress or direct ΔK histories. Integrates Paris-Erdogan, Walker (R-ratio), or Forman (near K_Ic) crack growth with SENT / CCT / surface geometry factor Y(a/W) to report final crack length, critical crack length, cycles to fracture, and projected operating life.",
            crack_params(),
        ),
        def(
            "ctl_life_gear",
            "Gear Fatigue Monitor (Bending S_F & Contact S_H)",
            "GER",
            "Post-processing: gear tooth-root bending and Hertzian flank pitting durability via iso6336 duty integration",
            "Gear durability monitor reading pinion torque and speed channels and invoking the open analytical involute contact & tooth-root bending engine (FZG Type-C spur, EV helical input stage, or custom geometry). Reports bending and pitting safety factors S_F / S_H, peak stresses, damages, and projected operating life.",
            gear_params(),
        ),
        def(
            "ctl_life_wear",
            "Sliding Wear (Archard) & Cavitation Erosion Life",
            "WET",
            "Post-processing: Archard sliding wear volume/depth and Knapp / Franc-Michel hydraulic cavitation erosion",
            "Surface wear and erosion life monitor supporting Archard sliding wear V = (K/H)∫|F_n||v_s|dt (normal force + sliding velocity) and Knapp / Franc-Michel hydraulic cavitation erosion when local pressure drops below vapor pressure p_v(T).",
            wear_params(),
        ),
        def(
            "ctl_life_mission",
            "Mission Profile Combiner (Multi-Case + LUT Histogram)",
            "MSN",
            "Post-processing: multi-case weighted mission profile combiner + inter-case macro thermal swings + ctl_lut1d / ctl_lut2d / TableAsset duty histograms",
            "Combines annual damage rates from any ctl_life_* monitor across all Case Setup operating regimes using inline weights, a ctl_lut1d or ctl_lut2d block on the model map, or a project TableAsset, and adds rainflow-counted inter-case macro thermal transition swings. Also supports standalone LUT duty-histogram evaluation on single-case runs.",
            mission_params(),
        ),
    ]
}

/// Per-attribute help overrides for the lifetime/reliability domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `ctl_life_*` monitors.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if is_life(kind) { Some(notes(kind)) } else { None }
}

/// Help text of a life monitor kind (component notes).
pub fn notes(kind: &str) -> &'static str {
    match kind {
        "ctl_life_fatigue" => {
            "Reads a stress or load channel after the run (stress [Pa] = scale · channel + offset). Supports ASTM E1049 rainflow + Basquin S-N (Goodman, Gerber, Soderberg, Morrow, Walker, Marin factors), Strain-Life LCF (Coffin-Manson-Basquin + Ramberg-Osgood + Neuber notch), Welch PSD spectral methods (Dirlik, narrow-band, Tovo-Benasciutti), and Steinberg 3-band vibration. Projection presets and user-defined JSON presets convert even tiny short-run damages into operating years and Weibull B10/B1 lives."
        }
        "ctl_life_solder" => {
            "Reads a temperature channel after the run and counts thermal cycles via ASTM E1049 rainflow (or periodic Downing-Socie closure in steady-state window mode). Supports Coffin-Manson, Norris-Landzberg (SnPb, SAC305, custom), Engelmaier shear-strain, and Darveaux strain-energy ΔW. Set mission_cycles_per_day on short transient runs (< 1 h) to avoid inflating the inferred daily cycle rate."
        }
        "ctl_life_bondwire" => {
            "Reads junction temperature (and optional device current) after the run. Evaluates LESIT (Held et al. 1997) or Bayerer (CIPS 2008) with optional automatic per-cycle t_on extraction, live I/n_wires, and Si IGBT, SiC MOSFET Al-wire, or Cu/Ag-sinter presets."
        }
        "ctl_life_aging" => {
            "Integrates thermal or electro-thermal aging damage D = ∫ dt / L(T) from a temperature channel: Arrhenius, Montsinger 10 K rule, voltage-derated capacitor, IEC insulation classes A/B/F/H/N + Simoni voltage stress, Emsley-Stevens transformer Kraft cellulose DP decay, Gillen elastomer compression-set, Wagner parabolic high-T oxidation, and LED L70 lumen maintenance."
        }
        "ctl_life_bearing" => {
            "Reads radial (and optional axial) load and speed channels after the run to compute basic ISO 281 L10 and modified L10m = a1·a_life·L10 life plus unified operating-year and Weibull B10/B1 projections."
        }
        "ctl_life_battery" => {
            "Reads current (and optional temperature and voltage) channels after the run. Supports Wang (2011) LiFePO4 and Schmalstieg (2014) NMC/NCA (with internal resistance rise ΔR0/R0), rainflow SOC-swing DOD weighting, and cold fast-charge Li-plating risk detection."
        }
        "ctl_life_alt" => {
            "Post-processes an elevated-stress accelerated test simulation against field use conditions using Arrhenius, Peck T+RH, Norris-Landzberg, Inverse Power Law, or Combined Eyring/Arrhenius+IPL models. Integrates equivalent field time ∫AF(t)dt and computes zero-failure Lipson-Sheth / Weibull chi-squared test duration sizing."
        }
        "ctl_life_power_module" => {
            "Multi-mechanism power-module reliability monitor combining timed-rainflow package interconnect fatigue (CIPS 08 Si IGBT, SiC MOSFET Al wire, Cu wire / Ag sinter, Double-Sided Cooling sintered Cu clip with 0.75× DBC peel relief, Press-Pack bondwire- & solder-free pressure contact with β = 4, LESIT, Custom, or User preset), die-attach solder fatigue (Norris-Landzberg / Engelmaier / Darveaux; exempt in Press-Pack), and DBC/AMB ceramic delamination (Al2O3 / AlN / Si3N4) through a series competing-risks Weibull model."
        }
        "ctl_life_semiconductor" => {
            "Die-level intrinsic wear-out monitor supporting gate-oxide TDDB (E, 1/E, and V models with Weibull area scaling), Black electromigration + Blech-length immortality check, NBTI/PBTI reaction-diffusion with AC recovery, Hot-Carrier Injection, and terrestrial cosmic-ray FIT with Ziegler barometric altitude scaling."
        }
        "ctl_life_capacitor" => {
            "DC-link capacitor lifetime monitor computing internal ESR ripple self-heating ΔT_core = I_rms²·ESR·R_th,ca and evaluating Al-Electrolytic or MKP Film wear-out under time-varying temperature, DC bus voltage, ripple current, and optional Peck humidity."
        }
        "ctl_life_creep" => {
            "High-temperature creep rupture monitor integrating Robinson life-fraction D_c = ∫dt/t_r(σ,T) via Larson-Miller or Norton-Bailey + Monkman-Grant with optional bilinear creep-fatigue interaction."
        }
        "ctl_life_crack" => {
            "Linear-elastic fracture mechanics fatigue crack-growth monitor integrating Paris-Erdogan, Walker, or Forman da/dN cycle-by-cycle with Y(a/W) geometry correction to fracture."
        }
        "ctl_life_gear" => {
            "Gear tooth-root bending and Hertzian flank contact fatigue monitor wrapping the open analytical involute gear rating and Palmgren-Miner duty integrator."
        }
        "ctl_life_wear" => {
            "Sliding wear (Archard V = K/H·∫|F_n||v_s|dt) and hydraulic cavitation erosion (Knapp / Franc-Michel when p < p_v(T)) lifetime monitor."
        }
        "ctl_life_mission" => {
            "Combines weighted steady-state annual damage from any ctl_life_* monitor across all Case Setup operating regimes using inline weights, a ctl_lut1d / ctl_lut2d block, or a project TableAsset, plus rainflow-counted inter-case macro thermal transition swings. In LUT duty histogram mode, evaluates 1D or 2D stress/temperature/ΔT duty tables directly on single- or multi-case runs."
        }
        _ => "",
    }
}

fn split_meas(s: &str) -> Option<(&str, &str)> {
    s.split_once('|').or_else(|| s.split_once(" / ")).map(|(a, b)| (a.trim(), b.trim()))
}

/// Model checks of all life monitors.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| is_life(&c.kind)) {
        let pp = P { comp: c, project: p, case: 0 };
        let err =
            |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        let warn =
            |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });

        let chans: &[&str] = match c.kind.as_str() {
            "ctl_life_battery" => &["meas", "t_meas", "v_meas"],
            "ctl_life_bearing" => &["meas", "ax_meas", "speed_meas"],
            "ctl_life_bondwire" => &["meas", "i_meas"],
            "ctl_life_alt" => &["meas", "stress_meas", "rh_meas"],
            "ctl_life_power_module" => &["meas", "t_c_meas", "i_meas", "v_dc_meas"],
            "ctl_life_semiconductor" => &["meas", "v_meas", "i_meas"],
            "ctl_life_capacitor" => &["meas", "v_meas", "i_meas"],
            "ctl_life_creep" => &["meas", "t_meas"],
            "ctl_life_gear" => &["meas", "speed_meas"],
            "ctl_life_wear" => &["meas", "vel_meas", "t_meas"],
            "ctl_life_mission" => &[], // mission combiner validates target_monitor, lut_comp, and optional t_meas below
            _ => &["meas"],
        };
        for (i, key) in chans.iter().enumerate() {
            let s = pp.get_opt(key).map(|_| pp.text(key)).unwrap_or_default();
            let s = s.trim();
            if s.is_empty() {
                if i == 0 {
                    warn(out, "no measured channel ('Component | channel'): the monitor reports nothing".into());
                }
                continue;
            }
            match split_meas(s) {
                Some((comp, _)) if !p.components.iter().any(|x| x.name == comp) => {
                    err(out, format!("channel '{s}': no component '{comp}'"))
                }
                Some((comp, _)) if p.components.iter().any(|x| x.name == comp && is_life(&x.kind)) => err(
                    out,
                    format!(
                        "channel '{s}': a life monitor has no channels to measure (its results appear after the run)"
                    ),
                ),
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
        // Common projection checks
        if let Some(df) = pp.get_opt("duty_factor").and_then(|_| pp.num("duty_factor").ok()) {
            if !(df > 0.0 && df <= 1.0) {
                err(out, "active duty_factor must be in (0, 1]".into());
            }
        }
        if let Some(hy) = pp.get_opt("op_hours_per_year").and_then(|_| pp.num("op_hours_per_year").ok()) {
            if !(hy > 0.0) {
                err(out, "op_hours_per_year must be positive".into());
            }
        }
        match c.kind.as_str() {
            "ctl_life_fatigue" => {
                let method = pp.choice("method");
                if method == METHODS[5] {
                    pos(out, "e_mod", "Young's modulus E");
                    pos(out, "sf", "the fatigue strength coefficient σf'");
                    pos(out, "ef", "the fatigue ductility coefficient εf'");
                    if let Ok(b) = pp.num("b") {
                        if !(b < 0.0) {
                            err(out, "the fatigue strength exponent b must be negative".into());
                        }
                    }
                    if let Ok(ce) = pp.num("c_exp") {
                        if !(ce < 0.0) {
                            err(out, "the fatigue ductility exponent c must be negative".into());
                        }
                    }
                } else {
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
                            None => err(
                                out,
                                format!("material '{}' not found in the project or the built-in library", id.trim()),
                            ),
                            Some(m) => {
                                if let Err(e) = sn::SnCurve::from_material(&m) {
                                    err(out, e);
                                }
                            }
                        }
                    } else if let Err(e) = sn::SnCurve::from_two_points(
                        pp.num("s1").unwrap_or(0.0),
                        pp.num("n1").unwrap_or(0.0),
                        pp.num("s2").unwrap_or(0.0),
                        pp.num("n2").unwrap_or(0.0),
                    ) {
                        err(out, e);
                    }
                    for k in ["k_surface", "k_size", "k_load", "k_temp", "k_rel", "k_misc"] {
                        pos(out, k, "the Marin factors");
                    }
                    let mc = pp.choice("mean_corr");
                    if src != SN_SOURCES[2]
                        && matches!(mc.as_str(), "Goodman" | "Gerber")
                        && pp.num("su").is_ok_and(|v| v <= 0.0)
                    {
                        err(out, format!("the {mc} correction needs the ultimate strength S_u"));
                    }
                    if src != SN_SOURCES[2] && mc == "Soderberg" && pp.num("sy").is_ok_and(|v| v <= 0.0) {
                        err(out, "the Soderberg correction needs the yield strength S_y".into());
                    }
                    if method == METHODS[4] {
                        pos(out, "st_zallow", "the allowable amplitude Z");
                        pos(out, "st_nref", "the reference cycles");
                        pos(out, "st_b", "the Steinberg exponent");
                    }
                    if SPECTRAL.contains(&method.as_str())
                        && c.params
                            .get("psd_segments")
                            .is_some_and(|v| matches!(v, crate::model::Value::Int(i) if *i < 0))
                    {
                        err(out, "the number of PSD segments must not be negative".into());
                    }
                    if p.study.out_dt <= 0.0 && SPECTRAL.contains(&method.as_str()) {
                        warn(out, "spectral fatigue needs a uniform output step (set the study's output step)".into());
                    }
                }
            }
            "ctl_life_solder" => {
                let pr = pp.choice("preset");
                if pr == SOLDER_PRESETS[4] || pr == SOLDER_PRESETS[5] {
                    pos(out, "dnp_mm", "distance to neutral point L_D");
                    pos(out, "solder_thick_mm", "solder thickness h_s");
                } else {
                    for (k, w) in [
                        ("n_ref", "the reference life"),
                        ("dt_ref", "the reference swing"),
                        ("f_ref", "the reference frequency"),
                        ("tmax_ref", "the reference peak temperature"),
                    ] {
                        pos(out, k, w);
                    }
                }
            }
            "ctl_life_bondwire" => {
                if pp.choice("model") == WIRE_MODELS[0] {
                    pos(out, "a", "the LESIT coefficient A");
                } else {
                    for (k, w) in [
                        ("t_on", "t_on"),
                        ("i_foot", "the current per bond foot"),
                        ("v_class", "the voltage class"),
                        ("d_wire", "the wire diameter"),
                    ] {
                        pos(out, k, w);
                    }
                }
            }
            "ctl_life_aging" => {
                let m = pp.choice("model");
                if m != AGING_MODELS[4] && m != AGING_MODELS[6] {
                    pos(out, "l_ref", "the reference life");
                }
                if m == AGING_MODELS[6] {
                    pos(out, "ox_xlim_m", "allowable oxide thickness");
                    pos(out, "ox_kp_ref", "parabolic rate constant");
                }
            }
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
            "ctl_life_alt" => {
                if let Ok(conf) = pp.num("confidence") {
                    if !(conf > 0.0 && conf < 1.0) {
                        err(out, "ALT confidence level must be in (0, 1)".into());
                    }
                }
                if let Ok(n_u) = pp.int("sample_size") {
                    if n_u < 1 {
                        err(out, "ALT sample size must be at least 1".into());
                    }
                }
            }
            "ctl_life_power_module" => {
                pos(out, "v_class", "blocking voltage class");
                pos(out, "d_wire", "bond wire diameter");
                let bw = pp.choice("bw_preset");
                if bw != PM_BONDWIRE_PRESETS[6] {
                    pos(out, "solder_n_ref", "solder reference life");
                }
                if bw == PM_BONDWIRE_PRESETS[7] {
                    let up = pp.text("user_preset");
                    let pj = pp.text("preset_json");
                    if presets::resolve_power_module_preset(&up, &pj).is_none() {
                        warn(out, "User preset selected on power module monitor, but no matching preset was found in ~/.openmultiphysics/life_presets.json or inline preset_json".into());
                    }
                }
            }
            "ctl_life_semiconductor" => {
                pos(out, "l_ref", "reference life L_ref");
                let m = pp.choice("model");
                if SEMI_TDDB.contains(&m.as_str()) {
                    pos(out, "t_ox_nm", "gate oxide thickness t_ox");
                    pos(out, "v_ref", "reference voltage V_ref");
                } else if m == SEMI_MODELS[3] {
                    pos(out, "line_area_um2", "interconnect cross-section");
                    pos(out, "j_ref", "reference current density");
                } else if m == SEMI_MODELS[6] {
                    pos(out, "v_rated", "rated blocking voltage");
                }
            }
            "ctl_life_capacitor" => {
                pos(out, "l_ref", "rated capacitor life L_ref");
                pos(out, "v_rated", "rated capacitor voltage V_rated");
            }
            "ctl_life_creep" => {
                if pp.boolean("include_fatigue") {
                    pos(out, "sf", "fatigue strength coefficient σf'");
                }
            }
            "ctl_life_crack" => {
                pos(out, "a0_m", "initial crack length a_0");
                pos(out, "a_max_m", "maximum crack length a_max");
                pos(out, "c_paris", "Paris coefficient C");
                pos(out, "k_ic", "fracture toughness K_Ic");
                if let (Ok(a0), Ok(am)) = (pp.num("a0_m"), pp.num("a_max_m")) {
                    if am <= a0 {
                        err(out, "maximum crack length a_max must exceed initial crack length a_0".into());
                    }
                }
            }
            "ctl_life_gear" => {
                pos(out, "k_a", "application factor K_A");
            }
            "ctl_life_wear" => {
                pos(out, "wear_limit_m", "allowable wear / erosion depth");
                if pp.choice("model") == WEAR_MODELS[0] {
                    pos(out, "hardness_pa", "surface hardness H");
                    pos(out, "contact_area_m2", "contact area A");
                }
            }
            "ctl_life_mission" => {
                let mode = pp.choice("mode");
                let lut_c = pp.text("lut_comp");
                let tab_n = pp.text("table_name");
                if mode == MISSION_MODES[0] {
                    let target = pp.text("target_monitor");
                    if target.trim().is_empty() {
                        warn(out, "no 'target_monitor' set: the multi-case mission combiner needs a ctl_life_* component name".into());
                    } else if !p.components.iter().any(|x| {
                        x.name.trim().eq_ignore_ascii_case(target.trim())
                            && is_life(&x.kind)
                            && x.kind != "ctl_life_mission"
                    }) {
                        err(
                            out,
                            format!("target_monitor '{}': no life monitor component with that name", target.trim()),
                        );
                    }
                    let t_q = pp.text("t_meas");
                    if !t_q.trim().is_empty() {
                        match split_meas(t_q.trim()) {
                            Some((comp, _)) if !p.components.iter().any(|x| x.name == comp) => {
                                err(out, format!("macro temperature channel '{}': no component '{comp}'", t_q.trim()));
                            }
                            Some((comp, _)) if p.components.iter().any(|x| x.name == comp && is_life(&x.kind)) => {
                                err(
                                    out,
                                    format!(
                                        "macro temperature channel '{}': cannot measure another life monitor",
                                        t_q.trim()
                                    ),
                                );
                            }
                            Some(_) => {}
                            None => warn(
                                out,
                                format!("macro temperature channel '{}' is not 'Component | channel'", t_q.trim()),
                            ),
                        }
                    }
                } else if mission::resolve_mission_table(p, &lut_c, &tab_n).is_none() {
                    err(out, "LUT duty histogram mode needs a valid ctl_lut1d / ctl_lut2d component ('lut_comp') or project TableAsset ('table_name')".into());
                }
                if !lut_c.trim().is_empty() && mission::resolve_mission_table(p, &lut_c, "").is_none() {
                    err(
                        out,
                        format!(
                            "lookup table '{lut_c}' not found as a valid ctl_lut1d, ctl_lut2d, or project TableAsset"
                        ),
                    );
                }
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
                    res.channels.push(ChannelMeta {
                        comp: c.name.clone(),
                        name: rep.hist_name.clone(),
                        unit: rep.hist_unit.clone(),
                    });
                    res.data.push(data);
                }
                let show = |n: &str| rep.get(n).map(|v| format!("{n} {}", fmt_num(v)));
                let parts: Vec<String> = [
                    "damage",
                    "life",
                    "estimated operating life",
                    "B10 life (yr)",
                    "mean acceleration factor",
                    "capacity loss",
                    "L10h",
                    "cycles counted",
                ]
                .iter()
                .filter_map(|n| show(n))
                .collect();
                log.push(format!(
                    "life monitor {}: {}{}",
                    c.name,
                    parts.join(", "),
                    if rep.note.is_empty() { String::new() } else { format!(" ({})", rep.note) }
                ));
            }
            Err(e) => log.push(format!("warning: life monitor {}: {e}", c.name)),
        }
    }
    log
}

fn jnum(a: &serde_json::Value, k: &str, d: f64) -> f64 {
    a.get(k).and_then(|v| v.as_f64()).unwrap_or(d)
}

/// Fatigue analysis of any result channel (or per-element FE stress-tensor history when
/// `method = "fe_map"` or `part` is specified) for the MCP tool `fatigue_analysis` and the CLI.
///
/// Channel mode arguments (JSON object): `channel` ('Component | channel', required),
/// `method` (rainflow | dirlik | narrow_band | tovo_benasciutti | steinberg | fe_map),
/// `scale`, `offset` (stress [Pa] = scale · channel + offset), `t_skip`, `gate`, `sf`, `b` (Basquin),
/// `su`, `sy`, `se`, `k_marin`, `mean_correction` (none | goodman | gerber | soderberg | morrow | walker),
/// `psd_segments`, `f_min`, `f_max`, `z_allow`, `n_ref`, `steinberg_b`, `natural_frequency`.
///
/// FE fatigue map mode (`method = "fe_map"` or explicit `part`): evaluates rainflow + Basquin/Miner
/// damage per element across `CaseResult::stress_tensors`, using optional `part`, `stress_metric`
/// (`signed_von_mises` | `max_principal` | `abs_max_principal`), `sf`, `b`, `su`, `sy`, `se`, `k_marin`,
/// `gate`, and `mean_correction`.
pub fn fatigue_tool(res: &CaseResult, a: &serde_json::Value) -> Result<String, String> {
    let raw_method = a.get("method").and_then(|v| v.as_str()).unwrap_or("rainflow");
    let part_arg = a.get("part").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty());
    let is_fe_map = matches!(
        raw_method.trim().to_ascii_lowercase().as_str(),
        "fe_map" | "fe_fatigue" | "fatigue_map" | "femap"
    ) || part_arg.is_some();

    if is_fe_map {
        let part = part_arg.or_else(|| {
            a.get("channel")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.contains('|'))
        });
        let sf = jnum(a, "sf", 900e6);
        let b = jnum(a, "b", -0.09);
        if !(sf > 0.0) || !(b < 0.0) {
            return Err("Basquin needs sf > 0 and b < 0".into());
        }
        let corr = MeanStressCorrection::parse(
            a.get("mean_correction").and_then(|v| v.as_str()).unwrap_or("none"),
        )?;
        let metric = FeStressMetric::parse(
            a.get("stress_metric").and_then(|v| v.as_str()).unwrap_or("signed_von_mises"),
        )?;
        let mat = FatigueMaterial {
            sf,
            b,
            su: jnum(a, "su", 0.0),
            sy: jnum(a, "sy", 0.0),
            se: jnum(a, "se", 0.0),
            k_marin: jnum(a, "k_marin", 1.0),
            gate: jnum(a, "gate", 0.0),
            haibach_below_se: a.get("haibach_below_se").and_then(|v| v.as_bool()).unwrap_or(false),
            metric,
        };
        let map = evaluate_case_fe_fatigue_map(res, part, &mat, corr)?;
        let mut ranked: Vec<(usize, f64, f64)> = map
            .elem_damage
            .iter()
            .zip(&map.elem_life_cycles)
            .enumerate()
            .map(|(i, (&d, &l))| (i, d, l))
            .collect();
        ranked.sort_by(|x, y| y.1.total_cmp(&x.1));
        let top_hotspots: Vec<serde_json::Value> = ranked
            .into_iter()
            .take(10)
            .map(|(elem, damage, life_cycles)| {
                serde_json::json!({
                    "elem": elem,
                    "damage": damage,
                    "life_cycles": if life_cycles.is_finite() { serde_json::json!(life_cycles) } else { serde_json::json!(null) },
                })
            })
            .collect();
        let out = serde_json::json!({
            "case": res.case,
            "part": map.part,
            "method": map.method,
            "elem_count": map.elem_damage.len(),
            "max_damage": map.max_damage,
            "min_life_cycles": if map.min_life_cycles.is_finite() { serde_json::json!(map.min_life_cycles) } else { serde_json::json!(null) },
            "critical_elem": map.critical_elem,
            "critical_pos_m": map.critical_pos,
            "top_hotspots": top_hotspots,
            "note": "Verification & engineering analysis aid only; not a substitute for qualified PE sign-off or physical qualification testing.",
        });
        return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
    }

    let q = a.get("channel").and_then(|v| v.as_str()).ok_or("'channel' ('Component | channel') is required")?;
    let method = match raw_method {
        "rainflow" => METHODS[0],
        "dirlik" => METHODS[1],
        "narrow_band" => METHODS[2],
        "tovo_benasciutti" => METHODS[3],
        "steinberg" => METHODS[4],
        o => {
            return Err(format!(
                "unknown method '{o}' (rainflow, dirlik, narrow_band, tovo_benasciutti, steinberg); or 'fe_map' for per-element FE stress tensors"
            ));
        }
    };
    let curve = curve_from_args(
        jnum(a, "sf", 900e6),
        jnum(a, "b", -0.09),
        jnum(a, "su", 0.0),
        jnum(a, "se", 0.0),
        a.get("mean_correction").and_then(|v| v.as_str()).unwrap_or("none"),
    );
    if !(curve.sf > 0.0) || !(curve.b < 0.0) {
        return Err("Basquin needs sf > 0 and b < 0".into());
    }
    let sa = StressAnalysis {
        curve,
        gate: jnum(a, "gate", 0.0),
        nseg: jnum(a, "psd_segments", 8.0).max(0.0) as usize,
        f_min: jnum(a, "f_min", 0.0),
        f_max: jnum(a, "f_max", 0.0),
        steinberg: spectral::Steinberg {
            z_allow: jnum(a, "z_allow", 1e-3),
            n_ref: jnum(a, "n_ref", 2e7),
            b: jnum(a, "steinberg_b", 6.4),
        },
        fn_hz: jnum(a, "natural_frequency", 0.0),
    };
    let r = analyze_stress_channel(
        res,
        q,
        jnum(a, "scale", 1.0),
        jnum(a, "offset", 0.0),
        method,
        &sa,
        jnum(a, "t_skip", 0.0),
    )?;
    let mut s = format!("fatigue of '{q}' by {method} (case {}):\n", res.case);
    for (n, v, u) in &r.metrics {
        s += &format!("  {n}: {} {u}\n", fmt_num(*v));
    }
    if !r.note.is_empty() {
        s += &format!("  note: {}\n", r.note);
    }
    Ok(s)
}
