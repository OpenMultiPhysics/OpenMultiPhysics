use crate::prelude::*;
use omp_core::life::alt::ALT_MODELS;
use omp_core::life::capacitor::CAP_PRESETS;
use omp_core::life::mission::{MACRO_LAWS, MISSION_MODES, MISSION_WEIGHT_MODES};
use omp_core::life::power_module::{PM_BONDWIRE_PRESETS, PM_DBC_PRESETS, PM_SOLDER_MODELS};
use omp_core::life::presets::OPERATING_PRESETS;
use omp_core::life::project::WINDOW_MODES;
use omp_core::life::semiconductor::SEMI_MODELS;

/// Die attach of both module monitors: sintered silver, no solder joint to fatigue. Fatigue of the sintered layer
/// itself is not modelled.
const SINTER_JSON: &str = r#"{"name":"Ag sinter","k_tech":0,"solder_exempt":true}"#;

/// Coupled 800 V SiC traction-inverter power stage: does the module reach a 15-year B10 life, and does it need copper
/// bond wires? Two field regimes (city, highway) and one accelerated life test (ALT: hot coolant, 960 V, 18 V gate, high
/// current) heat the junction through a two-stage thermal path. Post-processing monitors evaluate the last 12 s period:
/// - `SiC_Module_Life` (copper wire, sintered-silver die attach) and `AlWire_Life` (aluminium wire on the same die
///   attach): competing risks of bond wire and Si3N4 substrate (`ctl_life_power_module`). Sintered silver has no solder
///   joint to fatigue, so the solder mechanism is exempt (preset JSON). Fatigue of the sintered layer is not modelled, so
///   the ranking of the wire materials holds only while that layer outlives the wires.
/// - Gate-oxide TDDB (`ctl_life_semiconductor`), DC-link film capacitor (`ctl_life_capacitor`), zero-failure ALT sizing
///   (`ctl_life_alt`).
/// - Fleet mission (`ctl_life_mission`): 60 % city, 40 % highway from a `ctl_lut1d` block, plus 730 thermal trips per
///   year between the two regimes. The ALT is a test, not a field regime, so it has weight zero. The trips use the
///   Al-wire power-cycling law, conservative for copper wire; they are below 1 % of the damage.
///
/// Heat sources of the junction: conduction loss I^2 R(T) of `SiC_Channel` and the hard-switching loss
/// P_sw = V_DC * I * f_sw * (t_on + t_off) / 2 (Mohan, Undeland and Robbins, Power Electronics, linear
/// switching-transition model) with f_sw = 10 kHz and t_on + t_off = 100 ns, so P_sw = 5e-4 * V_DC * I:
/// 30 W (City, 800 V, 75 A), 40 W (Highway, 800 V, 100 A) and 72 W (ALT, 960 V, 150 A) at the pulse peak.
/// `V_DC_Bus` carries the phase current (series loop), so its delivered power is V_DC * I and the
/// `SwitchingLossCalc` gain block (a proportional `ctl_pid` with zero set-point) turns it into the `P`
/// of the `SwitchingLoss` heat source at the junction. The `R_CapESR` loss heats the DC-link capacitor node.
pub fn build() -> Project {
    let mut b = B::new(
        "SiC power module electro-thermal reliability, ALT and LUT mission profile",
        "Does a SiC traction-inverter module reach a 15-year B10 life, and does it need copper bond wires? The map couples the power stage, its thermal path and lifetime monitors; two field regimes and one accelerated life test run as cases, and a fleet mission combines the field regimes.\n\n\
Answer: with aluminium wires the fleet B10 life is 10.8 years and misses the target; with copper wires on the same sintered die attach it is 90 years. Fatigue of the sintered layer is not modelled: the ranking assumes it outlives the wires. The accelerated test (junction 175 °C) reaches its B10 in hundreds of hours.\n\n\
Model: 800 V stage, 5 s current pulses every 12 s, 60 s transient. Conduction loss (14 mΩ, α_R = 0.004 /K) and switching loss P_sw = 5e-4·V_DC·I (10 kHz, t_on + t_off = 100 ns) heat the junction through 0.11 K/W to the baseplate and 0.045 K/W to the coolant; the DC-link capacitor ripple heats its own node. Cases: City (55 °C, 75 A, junction peak 346 K, swing 14 K), Highway (65 °C, 100 A, 369 K, 26 K) and ALT (95 °C, 960 V, 150 A, 18 V gate, 448 K, 71 K).\n\n\
Monitors: module life with copper and with aluminium wire (B10 city 882 / 103 years, highway 40 / 4.6 years, ALT 510 / 59 h); gate-oxide TDDB; DC-link film capacitor; ALT sizing (12 units, 90 % confidence, about 1140 h to prove 30 000 h B10); fleet mission for each wire (60 % city, 40 % highway, 730 trips a year between them).",
    );

    // ------------------------------------------------------------------ Lane 1: Electro-thermal SiC stage, DC bus, gate drive, and ripple branch
    let i_phase = b.add(
        "el_isource",
        "I_PhasePulse",
        60.0,
        90.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(20.0)),
            ("v2", Value::Param("Ipeak".into())),
            ("rise", n(0.2)),
            ("fall", n(0.2)),
            ("width", n(5.0)),
            ("period", n(12.0)),
        ],
    );
    let r_sic = b.add(
        "el_resistor",
        "SiC_Channel",
        240.0,
        90.0,
        &[
            ("r", n(0.014)),
            ("alpha_r", n(0.004)),
            ("T_ref", n(25.0)),
        ],
    );

    let v_bus = b.add(
        "el_vsource",
        "V_DC_Bus",
        460.0,
        90.0,
        &[("wave", ch("DC")), ("dc", Value::Param("Vbus".into()))],
    );
    // bleeder / voltage-sense resistor: 0.64 W at 800 V, so the series bus source carries the phase current
    let r_bus = b.add("el_resistor", "R_BusSense", 620.0, 90.0, &[("r", n(1.0e6))]);

    let i_rip = b.add(
        "el_isource",
        "I_CapRipple",
        800.0,
        90.0,
        &[
            ("wave", ch("Sine")),
            ("amp", Value::Param("Icap".into())),
            ("freq", n(1.0)),
            ("offset", n(0.0)),
        ],
    );
    let r_esr = b.add("el_resistor", "R_CapESR", 960.0, 90.0, &[("r", n(0.004)), ("alpha_r", n(0.0))]);

    let v_gate = b.add(
        "el_vsource",
        "V_GateDrive",
        1140.0,
        90.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", Value::Param("Vgs".into())),
            ("rise", n(0.2)),
            ("fall", n(0.2)),
            ("width", n(5.0)),
            ("period", n(12.0)),
        ],
    );
    let r_gate = b.add("el_resistor", "R_GateLoad", 1300.0, 90.0, &[("r", n(1000.0))]);
    let gnd = b.add("el_ground", "PGND", 680.0, 210.0, &[]);

    // phase current loop through the SiC channel and the DC bus source (V_DC_Bus delivers V_DC * I)
    b.con(i_phase, "p", r_sic, "p");
    b.con(r_sic, "n", v_bus, "p");
    b.con(i_phase, "n", gnd, "p");

    b.con(v_bus, "p", r_bus, "p");
    b.con(r_bus, "n", gnd, "p");
    b.con(v_bus, "n", gnd, "p");

    b.con(i_rip, "p", r_esr, "p");
    b.con(r_esr, "n", gnd, "p");
    b.con(i_rip, "n", gnd, "p");

    b.con(v_gate, "p", r_gate, "p");
    b.con(r_gate, "n", gnd, "p");
    b.con(v_gate, "n", gnd, "p");

    // ------------------------------------------------------------------ Lane 2: Two-stage Cauer thermal network (Junction -> DBC Baseplate -> Coolant)
    let tj = b.add(
        "th_mass",
        "SiC_Junction",
        240.0,
        340.0,
        &[("c", n(1.8)), ("T0", Value::Param("Tcool".into()))],
    );
    let r_jc = b.add(
        "th_conduction",
        "Rth_jc",
        460.0,
        340.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.11))],
    );
    let tc = b.add(
        "th_mass",
        "Baseplate_DBC",
        680.0,
        340.0,
        &[("c", n(140.0)), ("T0", Value::Param("Tcool".into()))],
    );
    let r_ch = b.add(
        "th_conduction",
        "Rth_ch",
        900.0,
        340.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.045))],
    );
    let cool = b.add(
        "th_temperature",
        "Coolant",
        1120.0,
        340.0,
        &[("T", Value::Param("Tcool".into()))],
    );

    b.con(r_sic, "heat", tj, "node");
    b.con(tj, "node", r_jc, "a");
    b.con(r_jc, "b", tc, "node");
    b.con(tc, "node", r_ch, "a");
    b.con(r_ch, "b", cool, "node");

    // Hard-switching loss P_sw = 5e-4 * V_DC * I into the junction; DC-link capacitor ESR heat into its own node
    let sw_loss = b.add("th_heat_source", "SwitchingLoss", 240.0, 460.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    b.add(
        "ctl_pid",
        "SwitchingLossCalc",
        460.0,
        460.0,
        &[
            ("meas", txt("V_DC_Bus | power delivered")),
            ("sp", f(FnSpec::Const { v: 0.0 })),
            ("target", txt("SwitchingLoss | P")),
            ("kp", n(10.0e3 * 100.0e-9 / 2.0)), // f_sw * (t_on + t_off) / 2
            ("ki", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(1.0e5)),
        ],
    );
    let cap_node = b.add("th_mass", "DCLink_Cap", 900.0, 440.0, &[("c", n(5.0)), ("T0", Value::Param("Tcool".into()))]);
    let r_cap = b.add("th_conduction", "Rth_cap", 1120.0, 440.0, &[("mode", ch("Thermal resistance")), ("r", n(3.5))]);
    b.con(sw_loss, "node", tj, "node");
    b.con(r_esr, "heat", cap_node, "node");
    b.con(cap_node, "node", r_cap, "a");
    b.con(r_cap, "b", cool, "node");

    // ------------------------------------------------------------------ Lane 3: Component lifecycle, die wear-out, DC-link capacitor, and ALT sizing monitors
    module_monitor(&mut b, "SiC_Module_Life", 160.0, 510.0, PM_BONDWIRE_PRESETS[2]); // Cu wire / Ag sinter
    module_monitor(&mut b, "AlWire_Life", 160.0, 680.0, PM_BONDWIRE_PRESETS[1]); // SiC MOSFET (Al wire)
    b.add(
        "ctl_life_semiconductor",
        "GateOxide_TDDB",
        500.0,
        510.0,
        &[
            ("meas", txt("SiC_Junction | temperature")),
            ("v_meas", txt("R_GateLoad | voltage")),
            ("model", ch(SEMI_MODELS[0])), // TDDB (E-model)
            ("l_ref", n(1.0e5)),
            ("t_ref_c", n(150.0)),
            ("ea_ev", n(0.70)),
            ("t_ox_nm", n(50.0)),
            ("v_ref", n(15.0)),
            ("gamma_e", n(1.5)),
            ("gate_area_mm2", n(16.0)),
            ("ref_area_mm2", n(10.0)),
            ("operating_preset", ch(OPERATING_PRESETS[2])),
            ("window_mode", ch(WINDOW_MODES[1])),
            ("cycle_period", n(12.0)),
        ],
    );
    b.add(
        "ctl_life_capacitor",
        "DCLink_MKP_Life",
        840.0,
        510.0,
        &[
            ("meas", txt("Baseplate_DBC | temperature")),
            ("v_meas", txt("V_DC_Bus | voltage")),
            ("i_meas", txt("R_CapESR | current")),
            ("preset", ch(CAP_PRESETS[1])), // MKP Film
            ("l_ref", n(1.0e5)),
            ("t_ref_c", n(85.0)),
            ("v_rated", n(900.0)),
            ("v_exp", n(8.0)),
            ("esr", n(0.004)),
            ("r_th_ca", n(3.5)),
            ("tau_th", n(0.0)),
            ("operating_preset", ch(OPERATING_PRESETS[2])),
            ("window_mode", ch(WINDOW_MODES[1])),
            ("cycle_period", n(12.0)),
        ],
    );
    b.add(
        "ctl_life_alt",
        "ALT_Sizing",
        1180.0,
        510.0,
        &[
            ("meas", txt("SiC_Junction | temperature")),
            ("stress_meas", txt("V_DC_Bus | voltage")),
            ("model", ch(ALT_MODELS[4])), // Combined Arrhenius + Inverse-Power
            ("t_use_c", n(95.0)),
            ("ea_ev", n(0.70)),
            ("eyring_alpha", n(0.0)),
            ("stress_use", n(800.0)),
            ("stress_exp", n(4.0)),
            ("rh_exp", n(0.0)),
            ("sample_size", i(12)),
            ("confidence", n(0.90)),
            ("target_b10_h", n(30000.0)),
            ("test_duration_h", n(1000.0)),
            ("operating_preset", ch(OPERATING_PRESETS[2])),
        ],
    );

    // ------------------------------------------------------------------ Lane 4: LUT-driven Multi-Case Mission Profile Combiner
    b.add(
        "ctl_lut1d",
        "MissionWeightsLUT",
        380.0,
        680.0,
        &[
            ("inline_x", txt("1, 2, 3")),
            ("inline_y", txt("0.60, 0.40, 0.0")),
            ("extrap", ch("Clamp")),
        ],
    );
    fleet_mission(&mut b, "Fleet_Mission_Life", 720.0, "SiC_Module_Life");
    fleet_mission(&mut b, "AlWire_Fleet_Life", 1060.0, "AlWire_Life");

    // ------------------------------------------------------------------ Case Setup: City Cruise, Normal Highway & Accelerated Life Test
    b.p.cases.cases = [
        "City Cruise (800 V, 55 °C)",
        "Normal Highway (800 V, 65 °C)",
        "Accelerated Life Test (960 V, 95 °C)",
    ]
    .iter()
    .map(|name| Case { name: (*name).into(), active: true })
    .collect();
    b.p.cases.params = vec![
        CaseParam {
            name: "Tcool".into(),
            unit: "K".into(),
            description: "Coolant inlet temperature (55 °C city, 65 °C highway, 95 °C ALT)".into(),
            values: vec![328.15, 338.15, 368.15],
        },
        CaseParam {
            name: "Ipeak".into(),
            unit: "A".into(),
            description: "Peak traction phase current pulse through SiC channel".into(),
            values: vec![75.0, 100.0, 150.0],
        },
        CaseParam {
            name: "Vbus".into(),
            unit: "V".into(),
            description: "DC-link bus voltage (800 V normal vs 960 V ALT)".into(),
            values: vec![800.0, 800.0, 960.0],
        },
        CaseParam {
            name: "Vgs".into(),
            unit: "V".into(),
            description: "On-state gate-source oxide bias (15 V normal vs 18 V ALT)".into(),
            values: vec![15.0, 15.0, 18.0],
        },
        CaseParam {
            name: "Icap".into(),
            unit: "A".into(),
            description: "Peak sinusoidal DC-link capacitor ripple current".into(),
            values: vec![30.0, 45.0, 65.0],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 60.0;
    s.dt = 0.05;
    s.out_dt = 0.1;
    s.periodic_period = 12.0;
    s.gravity = [0.0; 3];
    b.p
}

/// Power-module life monitor on the junction and baseplate temperatures with sintered-silver die attach.
fn module_monitor(b: &mut B, name: &str, x: f32, y: f32, wire: &str) {
    b.add(
        "ctl_life_power_module",
        name,
        x,
        y,
        &[
            ("meas", txt("SiC_Junction | temperature")),
            ("t_c_meas", txt("Baseplate_DBC | temperature")),
            ("i_meas", txt("SiC_Channel | current")),
            ("v_dc_meas", txt("V_DC_Bus | voltage")),
            ("gate", n(1.0)),
            ("bw_preset", ch(wire)),
            ("preset_json", txt(SINTER_JSON)),
            ("auto_ton", yes()),
            ("n_wires", i(8)),
            ("v_class", n(1200.0)),
            ("d_wire", n(300.0)),
            ("solder_model", ch(PM_SOLDER_MODELS[3])), // Darveaux (SAC305 ΔW)
            ("solder_dnp_mm", n(4.5)),
            ("solder_d_cte_ppm", n(4.5)),
            ("solder_thick_mm", n(0.08)),
            ("solder_crack_mm", n(2.0)),
            ("dbc_preset", ch(PM_DBC_PRESETS[2])), // Si3N4 (AMB)
            ("operating_preset", ch(OPERATING_PRESETS[2])), // Industrial 1-Shift (2000 h/yr, 15 yr)
            ("window_mode", ch(WINDOW_MODES[1])), // Last steady-state period
            ("cycle_period", n(12.0)),
        ],
    );
}

/// Multi-case fleet combination of one module monitor, weighted by `MissionWeightsLUT`.
fn fleet_mission(b: &mut B, name: &str, x: f32, target: &str) {
    b.add(
        "ctl_life_mission",
        name,
        x,
        680.0,
        &[
            ("mode", ch(MISSION_MODES[0])), // Multi-case weighted
            ("target_monitor", txt(target)),
            ("weight_mode", ch(MISSION_WEIGHT_MODES[0])), // Fractional weights
            ("lut_comp", txt("MissionWeightsLUT")),
            ("t_meas", txt("SiC_Junction | temperature")),
            ("macro_cycles_per_year", n(730.0)), // 2 full macro thermal trips / day
            ("regime_sequence", txt("1, 2, 1")),
            ("macro_law", ch(MACRO_LAWS[0])), // Bayerer SiC MOSFET (Al wire)
            ("macro_ton", n(60.0)),
            ("macro_i_foot", n(18.0)),
            ("macro_v_class", n(1200.0)),
            ("macro_d_wire", n(300.0)),
            ("operating_preset", ch(OPERATING_PRESETS[2])), // Industrial 1-Shift (2000 h/yr, 15 yr)
        ],
    );
}
