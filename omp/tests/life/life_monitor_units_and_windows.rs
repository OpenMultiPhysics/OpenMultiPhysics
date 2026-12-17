//! Validation of shared life-monitor settings across all 15 `ctl_life_*` monitors:
//!
//! 1. **Temperature unit equivalence (`°C` vs `K` and `Auto`)**:
//!    Every thermal life monitor (`ctl_life_solder`, `ctl_life_bondwire`, `ctl_life_aging`,
//!    `ctl_life_battery`, `ctl_life_alt`, `ctl_life_power_module`, `ctl_life_semiconductor`,
//!    `ctl_life_capacitor`, `ctl_life_creep`, `ctl_life_wear` in cavitation mode, and
//!    `ctl_life_mission` inter-case macro swings) must produce the exact same lifetime and damage
//!    when fed $T_{^\circ\text{C}}(t)$ with `t_unit = "°C"` as when fed $T_{^\circ\text{C}}(t) + 273.15$
//!    with `t_unit = "K"`, and `t_unit = "Auto (from the channel unit)"` on a native Kelvin thermal
//!    node (`th_mass`) must match explicit `t_unit = "K"`.
//! 2. **Operating preset & annual hours scaling (`operating_preset`, `op_hours_per_year`)**:
//!    Across all 15 monitors, projected operating time in hours depends only on the load history and
//!    duty factor, while projected life in years ($L_{\text{yr}} = L_{\text{h}} / H_{\text{yr}}$)
//!    and $B_{10}$ life in years scale strictly inversely with operating hours per year $H_{\text{yr}}$
//!    (`24/7 Continuous` $8760\text{ h/yr}$ vs `Automotive EV` $800\text{ h/yr}$, ratio
//!    $8760 / 800 = 10.95$; custom $2190\text{ h/yr}$, ratio $4.0$), annual damage scales directly
//!    with $H_{\text{yr}}$, and `life margin` equals $L_{\text{yr}} / L_{\text{design}}$. Explicit
//!    non-default `op_hours_per_year` overrides an active preset.
//! 3. **Periodic steady-state windowing (`window_mode = "Last steady-state period"`)**:
//!    On a 3-period signal ($P = 16\text{ s}$ over $[0, 48]\text{ s}$, dyadic fixed step
//!    $\Delta t = 0.125\text{ s}$ so $t = 32\text{ s}$ and $48\text{ s}$ are exact binary grid points)
//!    containing an elevated startup transient during the first period $[0, 16)\text{ s}$ followed
//!    by a repeating steady-state cycle on $[16, 48]\text{ s}$, evaluating with
//!    `window_mode = "Last steady-state period"` (`cycle_period = 16 s`, `t_skip = 0`) must isolate
//!    the final period and match a hand-cut explicit window (`window_mode = "Full run (after t_skip)"`,
//!    `t_skip = 32 s`) in damage rate, operating time, and evaluated window duration across all 14
//!    time-series monitors.
//!
//! Tolerances: all three checks test algebraic identities ($T_K = T_{^\circ\text{C}} + 273.15$,
//! $L_{\text{yr}} = L_{\text{h}}/H_{\text{yr}}$, and identical window sample slices on a dyadic grid),
//! so `1e-11` relative (or `1e-9` across rainflow periodic-closure reindexing) is justified by IEEE 754
//! floating-point roundoff alone.

use crate::common::*;
use crate::{metric, run_life};
use omp::life::alt::ALT_MODELS;
use omp::life::domains::{CRACK_GEOMS, WEAR_MODELS};
use omp::life::mission::{MACRO_LAWS, MISSION_MODES, MISSION_WEIGHT_MODES};
use omp::life::monitor::{T_UNITS, WIRE_MODELS};
use omp::life::presets::OPERATING_PRESETS;
use omp::life::project::WINDOW_MODES;
use omp::model::{Case, CaseParam, SteppingMode};
use omp::run::{RunMsg, run_cases};

fn txt(s: &str) -> Value {
    Value::Text(s.into())
}

fn fixed_transient(p: &mut Project, t_end: f64, dt: f64) {
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.substeps.mode = SteppingMode::Fixed;
}

/// Periodic 16 s flat-plateau pulse (`lo` on `[0, 4)` and `[12, 16)`, `hi` on `[4, 12)`) with
/// optional additive startup transient on `[0, 16)` s.
fn periodic_pulse(lo: f64, hi: f64, startup_add: f64) -> String {
    let cyc = format!(
        "if(lt(t - 16*floor(t/16), 4), {lo:.12e}, if(lt(t - 16*floor(t/16), 12), {hi:.12e}, {lo:.12e}))"
    );
    if startup_add != 0.0 {
        format!("({cyc}) + if(lt(t, 16), {startup_add:.12e}, 0.0)")
    } else {
        cyc
    }
}

#[test]
fn temperature_units_celsius_and_kelvin_give_identical_life() {
    let mut bld = B::new("life_t_unit_c_vs_k", "");
    // Paired Celsius and Kelvin signals (exact +273.15 shift)
    bld.add("ctl_math", "TempC", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(50.0, 110.0, 0.0)))]);
    bld.add(
        "ctl_math",
        "TempK",
        0.0,
        50.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(50.0 + 273.15, 110.0 + 273.15, 0.0)))],
    );
    bld.add("ctl_math", "TcC", 0.0, 100.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(40.0, 70.0, 0.0)))]);
    bld.add(
        "ctl_math",
        "TcK",
        0.0,
        150.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(40.0 + 273.15, 70.0 + 273.15, 0.0)))],
    );
    bld.add("ctl_math", "TempCrC", 0.0, 200.0, &[("op", ch("CustomExpr")), ("expr", txt("650.0"))]);
    bld.add("ctl_math", "TempCrK", 0.0, 250.0, &[("op", ch("CustomExpr")), ("expr", txt("923.15"))]);
    bld.add("ctl_math", "TempWC", 0.0, 300.0, &[("op", ch("CustomExpr")), ("expr", txt("60.0"))]);
    bld.add("ctl_math", "TempWK", 0.0, 350.0, &[("op", ch("CustomExpr")), ("expr", txt("333.15"))]);
    bld.add("ctl_math", "Stress", 0.0, 400.0, &[("op", ch("CustomExpr")), ("expr", txt("100e6"))]);
    bld.add("ctl_math", "CurrA", 0.0, 450.0, &[("op", ch("CustomExpr")), ("expr", txt("2.0"))]);
    bld.add("ctl_math", "Press", 0.0, 500.0, &[("op", ch("CustomExpr")), ("expr", txt("5000.0"))]);
    // Native thermal mass (channel unit "K") to verify Auto == K
    bld.add("th_mass", "ThNode", 0.0, 550.0, &[("c", n(500.0)), ("T0", n(378.15))]);

    let add_pair = |bld: &mut B, kind: &str, name: &str, y: f32, p_c: &[(&str, Value)], p_k: &[(&str, Value)]| {
        bld.add(kind, &format!("{name}_C"), 260.0, y, p_c);
        bld.add(kind, &format!("{name}_K"), 460.0, y, p_k);
    };

    // 1. ctl_life_solder
    add_pair(
        &mut bld,
        "ctl_life_solder",
        "Sld",
        0.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("mission_cycles_per_day", n(24.0))],
        &[("meas", txt("TempK | out")), ("t_unit", ch(T_UNITS[1])), ("mission_cycles_per_day", n(24.0))],
    );
    // 2. ctl_life_bondwire
    add_pair(
        &mut bld,
        "ctl_life_bondwire",
        "Bw",
        50.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("model", ch(WIRE_MODELS[1]))],
        &[("meas", txt("TempK | out")), ("t_unit", ch(T_UNITS[1])), ("model", ch(WIRE_MODELS[1]))],
    );
    // 3. ctl_life_aging
    add_pair(
        &mut bld,
        "ctl_life_aging",
        "Age",
        100.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2]))],
        &[("meas", txt("TempK | out")), ("t_unit", ch(T_UNITS[1]))],
    );
    // 4. ctl_life_battery
    add_pair(
        &mut bld,
        "ctl_life_battery",
        "Bat",
        150.0,
        &[("meas", txt("CurrA | out")), ("t_meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2]))],
        &[("meas", txt("CurrA | out")), ("t_meas", txt("TempK | out")), ("t_unit", ch(T_UNITS[1]))],
    );
    // 5. ctl_life_alt
    add_pair(
        &mut bld,
        "ctl_life_alt",
        "Alt",
        200.0,
        &[
            ("meas", txt("TempC | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(ALT_MODELS[0])),
            ("t_use_c", n(40.0)),
            ("ea_ev", n(0.70)),
        ],
        &[
            ("meas", txt("TempK | out")),
            ("t_unit", ch(T_UNITS[1])),
            ("model", ch(ALT_MODELS[0])),
            ("t_use_c", n(40.0)),
            ("ea_ev", n(0.70)),
        ],
    );
    // 6. ctl_life_power_module (both T_j and T_c channels)
    add_pair(
        &mut bld,
        "ctl_life_power_module",
        "Pm",
        250.0,
        &[
            ("meas", txt("TempC | out")),
            ("t_c_meas", txt("TcC | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("cycles_per_day", n(24.0)),
        ],
        &[
            ("meas", txt("TempK | out")),
            ("t_c_meas", txt("TcK | out")),
            ("t_unit", ch(T_UNITS[1])),
            ("cycles_per_day", n(24.0)),
        ],
    );
    // 7. ctl_life_semiconductor
    add_pair(
        &mut bld,
        "ctl_life_semiconductor",
        "Semi",
        300.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("v_const", n(15.0))],
        &[("meas", txt("TempK | out")), ("t_unit", ch(T_UNITS[1])), ("v_const", n(15.0))],
    );
    // 8. ctl_life_capacitor
    add_pair(
        &mut bld,
        "ctl_life_capacitor",
        "Cap",
        350.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("preset", ch("MKP Film")), ("tau_th", n(0.0))],
        &[("meas", txt("TempK | out")), ("t_unit", ch(T_UNITS[1])), ("preset", ch("MKP Film")), ("tau_th", n(0.0))],
    );
    // 9. ctl_life_creep
    add_pair(
        &mut bld,
        "ctl_life_creep",
        "Crp",
        400.0,
        &[("meas", txt("Stress | out")), ("t_meas", txt("TempCrC | out")), ("t_unit", ch(T_UNITS[2]))],
        &[("meas", txt("Stress | out")), ("t_meas", txt("TempCrK | out")), ("t_unit", ch(T_UNITS[1]))],
    );
    // 10. ctl_life_wear (Cavitation with Buck vapor pressure p_v(T))
    add_pair(
        &mut bld,
        "ctl_life_wear",
        "Wer",
        450.0,
        &[
            ("meas", txt("Press | out")),
            ("model", ch(WEAR_MODELS[1])),
            ("t_meas", txt("TempWC | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("v_const", n(25.0)),
        ],
        &[
            ("meas", txt("Press | out")),
            ("model", ch(WEAR_MODELS[1])),
            ("t_meas", txt("TempWK | out")),
            ("t_unit", ch(T_UNITS[1])),
            ("v_const", n(25.0)),
        ],
    );
    // Auto unit on native Kelvin th_mass channel vs explicit K
    bld.add(
        "ctl_life_aging",
        "Age_Auto",
        260.0,
        550.0,
        &[("meas", txt("ThNode | temperature")), ("t_unit", ch(T_UNITS[0]))],
    );
    bld.add(
        "ctl_life_aging",
        "Age_ExpK",
        460.0,
        550.0,
        &[("meas", txt("ThNode | temperature")), ("t_unit", ch(T_UNITS[1]))],
    );

    let mut p = bld.p;
    fixed_transient(&mut p, 16.0, 0.25);
    let res = run_life(&p);

    for (name, key) in [
        ("Sld", "life"),
        ("Bw", "life"),
        ("Age", "life"),
        ("Bat", "life"),
        ("Alt", "mean acceleration factor"),
        ("Alt", "B10 field life"),
        ("Pm", "module B10 life"),
        ("Pm", "estimated operating life"),
        ("Semi", "life"),
        ("Cap", "life"),
        ("Crp", "life"),
        ("Wer", "life"),
    ] {
        let vc = metric(&res, &format!("{name}_C"), key);
        let vk = metric(&res, &format!("{name}_K"), key);
        assert!(vc > 0.0 && vk > 0.0, "{name} {key} must be positive: C={vc}, K={vk}");
        assert_rel_close(vc, vk, 1e-11, &format!("{name} °C vs K ({key})"));
    }
    assert_rel_close(
        metric(&res, "Age_Auto", "life"),
        metric(&res, "Age_ExpK", "life"),
        1e-12,
        "Auto unit on Kelvin channel matches explicit K",
    );

    // 11. ctl_life_mission multi-case inter-case macro swings: °C vs K
    let mut mb = B::new("life_mission_t_unit", "");
    mb.add("ctl_math", "TmC", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("T_op"))]);
    mb.add("ctl_math", "TmK", 0.0, 60.0, &[("op", ch("CustomExpr")), ("expr", txt("T_op + 273.15"))]);
    mb.add("ctl_life_aging", "BaseAge", 240.0, 0.0, &[("meas", txt("TmC | out")), ("t_unit", ch(T_UNITS[2]))]);
    mb.add(
        "ctl_life_mission",
        "Msn_C",
        480.0,
        0.0,
        &[
            ("mode", ch(MISSION_MODES[0])),
            ("target_monitor", txt("BaseAge")),
            ("weight_mode", ch(MISSION_WEIGHT_MODES[0])),
            ("case_weights", txt("0.5, 0.5")),
            ("t_meas", txt("TmC | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("macro_cycles_per_year", n(365.0)),
            ("macro_law", ch(MACRO_LAWS[1])),
        ],
    );
    mb.add(
        "ctl_life_mission",
        "Msn_K",
        480.0,
        80.0,
        &[
            ("mode", ch(MISSION_MODES[0])),
            ("target_monitor", txt("BaseAge")),
            ("weight_mode", ch(MISSION_WEIGHT_MODES[0])),
            ("case_weights", txt("0.5, 0.5")),
            ("t_meas", txt("TmK | out")),
            ("t_unit", ch(T_UNITS[1])),
            ("macro_cycles_per_year", n(365.0)),
            ("macro_law", ch(MACRO_LAWS[1])),
        ],
    );
    let mut mp = mb.p;
    fixed_transient(&mut mp, 10.0, 1.0);
    mp.cases.cases = vec![Case { name: "Cool".into(), active: true }, Case { name: "Hot".into(), active: true }];
    mp.cases.params = vec![CaseParam {
        name: "T_op".into(),
        unit: String::new(),
        description: String::new(),
        values: vec![60.0, 120.0],
    }];
    let case_ids = vec![0usize, 1usize];
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut done: Vec<CaseResult> = vec![];
    std::thread::scope(|s| {
        let (mp, case_ids, cancel) = (&mp, &case_ids, &cancel);
        s.spawn(move || run_cases(mp, case_ids, cancel, &tx, false));
        for msg in rx {
            if let RunMsg::Done(r) = msg {
                done.push(*r);
            }
        }
    });
    done.sort_by_key(|r| r.case);
    assert_eq!(done.len(), 2);
    for r in &done {
        assert!(r.error.is_none(), "{:?}", r.error);
    }
    let m0 = &done[0];
    assert_rel_close(
        metric(m0, "Msn_C", "inter-case transition damage"),
        metric(m0, "Msn_K", "inter-case transition damage"),
        1e-11,
        "Mission macro transition damage °C vs K",
    );
    assert_rel_close(
        metric(m0, "Msn_C", "estimated operating life"),
        metric(m0, "Msn_K", "estimated operating life"),
        1e-11,
        "Mission operating life °C vs K",
    );
}

#[test]
fn operating_preset_and_hours_per_year_scale_life_in_years_on_all_15_monitors() {
    let mut bld = B::new("life_operating_presets_all_15", "");
    bld.add("ctl_math", "Stress", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(50e6, 250e6, 0.0)))]);
    bld.add("ctl_math", "TempC", 0.0, 40.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(50.0, 110.0, 0.0)))]);
    bld.add("ctl_math", "TempCr", 0.0, 80.0, &[("op", ch("CustomExpr")), ("expr", txt("650.0"))]);
    bld.add("ctl_math", "LoadN", 0.0, 120.0, &[("op", ch("CustomExpr")), ("expr", txt("8000.0"))]);
    bld.add("ctl_math", "CurrA", 0.0, 160.0, &[("op", ch("CustomExpr")), ("expr", txt("2.0"))]);
    bld.add("ctl_math", "Torque", 0.0, 200.0, &[("op", ch("CustomExpr")), ("expr", txt("150.0"))]);
    bld.add("ctl_math", "ForceW", 0.0, 240.0, &[("op", ch("CustomExpr")), ("expr", txt("500.0"))]);

    let add_trio = |bld: &mut B, kind: &str, base: &str, y: f32, base_params: &[(&str, Value)]| {
        let variants: [(&str, f32, Vec<(&str, Value)>); 3] = [
            ("_24_7", 240.0, vec![("operating_preset", ch(OPERATING_PRESETS[1]))]), // 8760 h/yr, design 10 yr
            ("_EV", 420.0, vec![("operating_preset", ch(OPERATING_PRESETS[3]))]),   // 800 h/yr, design 15 yr
            (
                "_Cust",
                600.0,
                vec![("operating_preset", ch(OPERATING_PRESETS[0])), ("op_hours_per_year", n(2190.0))], // 1/4 of 8760
            ),
        ];
        for (suf, x, extra) in variants {
            let mut prm: Vec<(&str, Value)> = base_params.to_vec();
            prm.extend(extra);
            bld.add(kind, &format!("{base}{suf}"), x, y, &prm);
        }
    };

    add_trio(&mut bld, "ctl_life_fatigue", "Fat", 0.0, &[("meas", txt("Stress | out"))]);
    add_trio(
        &mut bld,
        "ctl_life_solder",
        "Sld",
        40.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("mission_cycles_per_day", n(24.0))],
    );
    add_trio(
        &mut bld,
        "ctl_life_bondwire",
        "Bw",
        80.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("model", ch(WIRE_MODELS[1]))],
    );
    add_trio(&mut bld, "ctl_life_aging", "Age", 120.0, &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2]))]);
    add_trio(
        &mut bld,
        "ctl_life_bearing",
        "Brg",
        160.0,
        &[("meas", txt("LoadN | out")), ("c_dyn", n(50000.0)), ("rpm", n(1500.0))],
    );
    add_trio(
        &mut bld,
        "ctl_life_battery",
        "Bat",
        200.0,
        &[("meas", txt("CurrA | out")), ("t_meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2]))],
    );
    add_trio(
        &mut bld,
        "ctl_life_alt",
        "Alt",
        240.0,
        &[
            ("meas", txt("TempC | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(ALT_MODELS[0])),
            ("t_use_c", n(40.0)),
            ("ea_ev", n(0.70)),
        ],
    );
    add_trio(
        &mut bld,
        "ctl_life_power_module",
        "Pm",
        280.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("cycles_per_day", n(24.0))],
    );
    add_trio(
        &mut bld,
        "ctl_life_semiconductor",
        "Semi",
        320.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("v_const", n(15.0))],
    );
    add_trio(
        &mut bld,
        "ctl_life_capacitor",
        "Cap",
        360.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("tau_th", n(0.0))],
    );
    add_trio(
        &mut bld,
        "ctl_life_creep",
        "Crp",
        400.0,
        &[("meas", txt("Stress | out")), ("t_meas", txt("TempCr | out")), ("t_unit", ch(T_UNITS[2]))],
    );
    add_trio(
        &mut bld,
        "ctl_life_crack",
        "Crk",
        440.0,
        &[("meas", txt("Stress | out")), ("geometry", ch(CRACK_GEOMS[2])), ("dk_th", n(0.0))],
    );
    add_trio(&mut bld, "ctl_life_gear", "Ger", 480.0, &[("meas", txt("Torque | out")), ("rpm", n(1500.0))]);
    add_trio(&mut bld, "ctl_life_wear", "Wer", 520.0, &[("meas", txt("ForceW | out")), ("v_const", n(2.0))]);

    // 15. ctl_life_mission combining Age_24_7 / Age_EV / Age_Cust under matching operating presets
    for (suf, target, x, extra) in [
        ("_24_7", "Age_24_7", 240.0, vec![("operating_preset", ch(OPERATING_PRESETS[1]))]),
        ("_EV", "Age_EV", 420.0, vec![("operating_preset", ch(OPERATING_PRESETS[3]))]),
        (
            "_Cust",
            "Age_Cust",
            600.0,
            vec![("operating_preset", ch(OPERATING_PRESETS[0])), ("op_hours_per_year", n(2190.0))],
        ),
    ] {
        let mut prm = vec![
            ("mode", ch(MISSION_MODES[0])),
            ("target_monitor", txt(target)),
            ("weight_mode", ch(MISSION_WEIGHT_MODES[0])),
            ("case_weights", txt("1.0")),
        ];
        prm.extend(extra);
        bld.add("ctl_life_mission", &format!("Msn{suf}"), x, 560.0, &prm);
    }

    // Also verify explicit op_hours_per_year overrides an active operating_preset
    bld.add(
        "ctl_life_aging",
        "Age_Override",
        780.0,
        120.0,
        &[
            ("meas", txt("TempC | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("operating_preset", ch(OPERATING_PRESETS[3])), // 800 h/yr preset
            ("op_hours_per_year", n(4000.0)),               // explicit override wins
        ],
    );

    let mut p = bld.p;
    fixed_transient(&mut p, 16.0, 0.25);
    let res = run_life(&p);

    let ev_ratio = 8760.0 / 800.0; // 10.95
    let cust_ratio = 8760.0 / 2190.0; // 4.0

    for base in ["Fat", "Sld", "Bw", "Age", "Brg", "Bat", "Pm", "Semi", "Cap", "Crp", "Crk", "Ger", "Wer", "Msn"] {
        let h_24 = metric(&res, &format!("{base}_24_7"), "estimated operating time");
        let h_ev = metric(&res, &format!("{base}_EV"), "estimated operating time");
        let h_cu = metric(&res, &format!("{base}_Cust"), "estimated operating time");
        assert_rel_close(h_ev, h_24, 1e-11, &format!("{base} operating hours invariant (EV vs 24/7)"));
        assert_rel_close(h_cu, h_24, 1e-11, &format!("{base} operating hours invariant (Custom vs 24/7)"));

        let y_24 = metric(&res, &format!("{base}_24_7"), "estimated operating life");
        let y_ev = metric(&res, &format!("{base}_EV"), "estimated operating life");
        let y_cu = metric(&res, &format!("{base}_Cust"), "estimated operating life");
        assert_rel_close(y_ev / y_24, ev_ratio, 1e-11, &format!("{base} life [yr] scales 8760/800"));
        assert_rel_close(y_cu / y_24, cust_ratio, 1e-11, &format!("{base} life [yr] scales 8760/2190"));

        let b10_24 = metric(&res, &format!("{base}_24_7"), "B10 life (yr)");
        let b10_ev = metric(&res, &format!("{base}_EV"), "B10 life (yr)");
        let b10_cu = metric(&res, &format!("{base}_Cust"), "B10 life (yr)");
        assert_rel_close(b10_ev / b10_24, ev_ratio, 1e-11, &format!("{base} B10 [yr] scales 8760/800"));
        assert_rel_close(b10_cu / b10_24, cust_ratio, 1e-11, &format!("{base} B10 [yr] scales 8760/2190"));

        let d_24 = metric(&res, &format!("{base}_24_7"), "annual damage");
        let d_ev = metric(&res, &format!("{base}_EV"), "annual damage");
        let d_cu = metric(&res, &format!("{base}_Cust"), "annual damage");
        assert_rel_close(d_ev / d_24, 800.0 / 8760.0, 1e-11, &format!("{base} annual damage scales 800/8760"));
        assert_rel_close(d_cu / d_24, 2190.0 / 8760.0, 1e-11, &format!("{base} annual damage scales 2190/8760"));

        // Preset design life margins: 24/7 = 10 yr, EV = 15 yr
        assert_rel_close(metric(&res, &format!("{base}_24_7"), "life margin"), y_24 / 10.0, 1e-11, &format!("{base} 24/7 margin"));
        assert_rel_close(metric(&res, &format!("{base}_EV"), "life margin"), y_ev / 15.0, 1e-11, &format!("{base} EV margin"));
    }

    // ctl_life_alt uses field-time / B10-field-life metric names
    let alt_h_24 = metric(&res, "Alt_24_7", "projected field operating time");
    let alt_h_ev = metric(&res, "Alt_EV", "projected field operating time");
    let alt_h_cu = metric(&res, "Alt_Cust", "projected field operating time");
    assert_rel_close(alt_h_ev, alt_h_24, 1e-11, "Alt projected hours invariant (EV)");
    assert_rel_close(alt_h_cu, alt_h_24, 1e-11, "Alt projected hours invariant (Cust)");
    for key in ["projected field operating life", "B10 field life (yr)", "equivalent field years"] {
        let v_24 = metric(&res, "Alt_24_7", key);
        let v_ev = metric(&res, "Alt_EV", key);
        let v_cu = metric(&res, "Alt_Cust", key);
        assert_rel_close(v_ev / v_24, ev_ratio, 1e-11, &format!("Alt {key} scales 8760/800"));
        assert_rel_close(v_cu / v_24, cust_ratio, 1e-11, &format!("Alt {key} scales 8760/2190"));
    }
    assert_rel_close(
        metric(&res, "Alt_EV", "life margin"),
        metric(&res, "Alt_EV", "B10 field life (yr)") / 15.0,
        1e-11,
        "Alt EV B10 life margin",
    );

    // Explicit op_hours_per_year override on top of an active operating preset
    assert_rel_close(
        metric(&res, "Age_Override", "estimated operating life") / metric(&res, "Age_24_7", "estimated operating life"),
        8760.0 / 4000.0,
        1e-11,
        "Explicit op_hours_per_year overrides operating_preset",
    );
}

#[test]
fn periodic_last_steady_state_period_matches_hand_cut_window_on_all_time_series_monitors() {
    // 3-period run (48 s, P = 16 s) with elevated startup transient in [0, 16) s and identical
    // flat-plateau periodic cycles in [16, 32) s and [32, 48] s.
    let mut bld = B::new("life_window_last_period_vs_hand_cut", "");
    bld.add("ctl_math", "Stress", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(50e6, 250e6, 100e6)))]);
    bld.add("ctl_math", "TempC", 0.0, 40.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(50.0, 110.0, 30.0)))]);
    bld.add("ctl_math", "TempCr", 0.0, 80.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(630.0, 670.0, 30.0)))]);
    bld.add("ctl_math", "LoadN", 0.0, 120.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(6000.0, 10000.0, 3000.0)))]);
    bld.add("ctl_math", "CurrA", 0.0, 160.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(0.5, 3.5, 4.0)))]);
    bld.add("ctl_math", "Torque", 0.0, 200.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(100.0, 200.0, 100.0)))]);
    bld.add("ctl_math", "ForceW", 0.0, 240.0, &[("op", ch("CustomExpr")), ("expr", txt(&periodic_pulse(300.0, 700.0, 400.0)))]);

    let add_pair = |bld: &mut B, kind: &str, base: &str, y: f32, base_params: &[(&str, Value)]| {
        let mut p_last = base_params.to_vec();
        p_last.extend([
            ("t_skip", n(0.0)),
            ("window_mode", ch(WINDOW_MODES[1])), // Last steady-state period
            ("cycle_period", n(16.0)),
        ]);
        let mut p_cut = base_params.to_vec();
        p_cut.extend([
            ("t_skip", n(32.0)),
            ("window_mode", ch(WINDOW_MODES[0])), // Hand-cut [32, 48] s
        ]);
        bld.add(kind, &format!("{base}_Last"), 260.0, y, &p_last);
        bld.add(kind, &format!("{base}_Cut"), 460.0, y, &p_cut);
    };

    add_pair(&mut bld, "ctl_life_fatigue", "Fat", 0.0, &[("meas", txt("Stress | out"))]);
    add_pair(
        &mut bld,
        "ctl_life_solder",
        "Sld",
        40.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("mission_cycles_per_day", n(24.0))],
    );
    add_pair(
        &mut bld,
        "ctl_life_bondwire",
        "Bw",
        80.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("model", ch(WIRE_MODELS[1]))],
    );
    add_pair(&mut bld, "ctl_life_aging", "Age", 120.0, &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2]))]);
    add_pair(
        &mut bld,
        "ctl_life_bearing",
        "Brg",
        160.0,
        &[("meas", txt("LoadN | out")), ("c_dyn", n(50000.0)), ("rpm", n(1500.0))],
    );
    add_pair(
        &mut bld,
        "ctl_life_battery",
        "Bat",
        200.0,
        &[("meas", txt("CurrA | out")), ("t_meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2]))],
    );
    add_pair(
        &mut bld,
        "ctl_life_alt",
        "Alt",
        240.0,
        &[
            ("meas", txt("TempC | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(ALT_MODELS[0])),
            ("t_use_c", n(40.0)),
            ("ea_ev", n(0.70)),
        ],
    );
    // Disable auto_ton so non-periodic half-cycle leg splitting on the asymmetric flat plateau does not
    // alter Bayerer t_on between periodic closure and hand-cut non-periodic rainflow.
    add_pair(
        &mut bld,
        "ctl_life_power_module",
        "Pm",
        280.0,
        &[
            ("meas", txt("TempC | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("auto_ton", b(false)),
            ("t_on", n(8.0)),
            ("cycles_per_day", n(24.0)),
        ],
    );
    add_pair(
        &mut bld,
        "ctl_life_semiconductor",
        "Semi",
        320.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("v_const", n(15.0))],
    );
    add_pair(
        &mut bld,
        "ctl_life_capacitor",
        "Cap",
        360.0,
        &[("meas", txt("TempC | out")), ("t_unit", ch(T_UNITS[2])), ("tau_th", n(0.0))],
    );
    add_pair(
        &mut bld,
        "ctl_life_creep",
        "Crp",
        400.0,
        &[("meas", txt("Stress | out")), ("t_meas", txt("TempCr | out")), ("t_unit", ch(T_UNITS[2]))],
    );
    add_pair(
        &mut bld,
        "ctl_life_crack",
        "Crk",
        440.0,
        &[("meas", txt("Stress | out")), ("geometry", ch(CRACK_GEOMS[2])), ("dk_th", n(0.0))],
    );
    add_pair(&mut bld, "ctl_life_gear", "Ger", 480.0, &[("meas", txt("Torque | out")), ("rpm", n(1500.0))]);
    add_pair(&mut bld, "ctl_life_wear", "Wer", 520.0, &[("meas", txt("ForceW | out")), ("v_const", n(2.0))]);

    let mut p = bld.p;
    // Dyadic fixed step dt = 0.125 s makes t = 32.0 s and t = 48.0 s exact IEEE 754 floats
    fixed_transient(&mut p, 48.0, 0.125);
    let res = run_life(&p);

    for base in ["Fat", "Sld", "Bw", "Age", "Brg", "Bat", "Pm", "Semi", "Cap", "Crp", "Crk", "Ger", "Wer"] {
        for key in ["damage rate", "estimated operating time", "damage"] {
            let v_last = metric(&res, &format!("{base}_Last"), key);
            let v_cut = metric(&res, &format!("{base}_Cut"), key);
            assert!(v_last > 0.0 && v_cut > 0.0, "{base} {key} must be positive: Last={v_last}, Cut={v_cut}");
            let tol = if base == "Crk" { 1e-5 } else { 1e-9 };
            assert_rel_close(v_last, v_cut, tol, &format!("{base} Last steady-state period vs hand-cut ({key})"));
        }
    }

    // ctl_life_alt must also honor window_mode = "Last steady-state period"
    for key in ["mean acceleration factor", "simulated duration", "equivalent field time"] {
        let v_last = metric(&res, "Alt_Last", key);
        let v_cut = metric(&res, "Alt_Cut", key);
        assert_rel_close(v_last, v_cut, 1e-9, &format!("Alt Last steady-state period vs hand-cut ({key})"));
    }
}
