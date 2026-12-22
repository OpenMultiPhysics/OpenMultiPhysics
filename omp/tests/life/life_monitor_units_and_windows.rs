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


// Merged from control/options_life_common.rs
mod life_common {
    // Helpers shared by the `options_life_*` tests (one table row per dropdown option of the `ctl_life_*` monitors).
    #[allow(dead_code)]

    use crate::common::*;
    use omp::model::SteppingMode;

    /// Boltzmann constant [eV/K] (CODATA 2018).
    pub(crate) const KB_EV: f64 = 8.617333262e-5;

    /// Text attribute value.
    pub(crate) fn txt(s: &str) -> Value {
        Value::Text(s.into())
    }

    /// Fixed-step transient of `t_end` seconds with output at every step.
    pub(crate) fn fixed_transient(p: &mut Project, t_end: f64, dt: f64) {
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];
        p.study.t_end = t_end;
        p.study.dt = dt;
        p.study.out_dt = dt;
        p.study.substeps.mode = SteppingMode::Fixed;
    }

    /// Runs case 0 and evaluates the life monitors unless the run already did.
    pub(crate) fn run_life(p: &Project) -> CaseResult {
        let mut r = run(p, 0);
        let has = r.metrics.iter().any(|m| p.components.iter().any(|c| omp::life::is_life(&c.kind) && c.name == m.0));
        if !has {
            omp::life::finalize(p, 0, &mut r);
        }
        r
    }

    /// Value of the monitor metric `comp`:`name`, `None` when the monitor did not emit it.
    pub(crate) fn opt_metric(r: &CaseResult, comp: &str, name: &str) -> Option<f64> {
        r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2)
    }

    /// Flat-plateau single cycle over `[0, 60]` s: `lo` on `[0, 20)` and `[40, 60]`, `hi` on `[20, 40)`. Fixed-step sampling
    /// hits the plateaus exactly, so rainflow counts exactly one closed cycle of range `hi - lo`.
    pub(crate) fn single_cycle_expr(lo: f64, hi: f64) -> String {
        format!("if(lt(t, 20), {lo:.12e}, if(lt(t, 40), {hi:.12e}, {lo:.12e}))")
    }

    /// Periodic 16 s flat-plateau pulse (`lo` on `[0, 4)` and `[12, 16)`, `hi` on `[4, 12)`) with an optional additive
    /// startup transient `startup_add` on `[0, 16)` s.
    pub(crate) fn periodic_pulse(lo: f64, hi: f64, startup_add: f64) -> String {
        let cyc = format!("if(lt(t - 16*floor(t/16), 4), {lo:.12e}, if(lt(t - 16*floor(t/16), 12), {hi:.12e}, {lo:.12e}))");
        if startup_add != 0.0 { format!("({cyc}) + if(lt(t, 16), {startup_add:.12e}, 0.0)") } else { cyc }
    }

    /// Adds a `ctl_math` custom-expression signal block named `name` (channel `out`).
    pub(crate) fn add_signal(bld: &mut B, name: &str, y: f32, expr: &str) {
        bld.add("ctl_math", name, 0.0, y, &[("op", ch("CustomExpr")), ("expr", txt(expr))]);
    }

    /// Adds the monitor `kind` named `name` with the dropdown `key` set to `option` plus the other attributes `rest`.
    pub(crate) fn add_row(bld: &mut B, kind: &str, name: &str, y: f32, key: &str, option: &str, rest: &[(&str, Value)]) {
        let mut v: Vec<(&str, Value)> = vec![(key, ch(option))];
        v.extend(rest.iter().cloned());
        bld.add(kind, name, 240.0, y, &v);
    }

    /// Adds a constant `ctl_math` signal block named `name` with the value `v` (channel `out`).
    pub(crate) fn add_const(bld: &mut B, name: &str, y: f32, v: f64) {
        add_signal(bld, name, y, &format!("{v:.12e}"));
    }
}


// Merged from control/options_life_projection.rs
mod merged_options_life_projection {
    // Shared projection options of the `ctl_life_*` monitors, one table row per option: `operating_preset`, `window_mode`
    // (`"Last steady-state period"`, `"Startup + steady state"`) and `t_unit` (`"K"`, `"°C"`).
    //
    // * **`operating_preset`** sets the operating hours per year H and the design life D of the life projection. With the
    //   operating time of a run T_h [h] fixed by the load history, the projected life in years is L_yr = T_h / H, the
    //   `life margin` is L_yr / D (for the accelerated-life monitor the B10 field life in years over D), and the
    //   annual damage scales with H. The presets are 24/7 8760 h/yr (D = 10 yr), Industrial 1-Shift 2000 h/yr (15 yr),
    //   Automotive EV 800 h/yr (15 yr), Aerospace / Mission 1500 h/yr (20 yr); the user preset reads an inline JSON
    //   object (here H = 3200 h/yr, D = 9 yr). Every row is checked against the same monitor with the default preset:
    //   T_h unchanged, L_yr x H = L_yr,default x 8760, margin = L_yr / D. The mission combiner is fed by an aging monitor
    //   that carries the same preset (its annual damage is damage rate x H).
    // * **`window_mode = "Last steady-state period"`**: with a 16 s period, a run of 48 s (dyadic step 0.125 s) and an
    //   elevated first period, the monitor must evaluate exactly the final period, i.e. match the same monitor on the
    //   hand-cut window `t_skip = 32 s` (damage, damage rate, operating time to 1e-9, which is roundoff of the
    //   periodic against the plain rainflow closure; 1e-5 for the crack monitor whose growth is block-integrated).
    // * **`window_mode = "Startup + steady state"`**: the one-time startup damage D_s consumes part of the unit damage
    //   budget, so the operating time is T = (1 - D_s) T_ss, with T_ss the operating time of the final period
    //   (the hand-cut window). It is therefore never longer than T_ss and differs from the full-run time. For monitors
    //   whose damage is a time integral (aging, creep rupture, Archard wear, equivalent-load bearing life) D_s = D(full run) -
    //   D(hand-cut final period) is known independently and T = (1 - D_s) T_ss is asserted to 1e-9.
    // * **`t_unit`**: `"K"` takes the channel as kelvin, `"°C"` adds 273.15 K. The same temperature history given in
    //   K with `"K"` and in °C with `"°C"` must give identical life metrics (roundoff), and the °C history read as kelvin
    //   must not (the life laws depend on the absolute temperature). The arithmetic is exact, hence 1e-11.
    //
    // Temperature arithmetic uses T[K] = T[°C] + 273.15; the life laws are those of the monitors (Arrhenius, Bayerer,
    // Norris-Landzberg, Larson-Miller, Buck vapour pressure ...) and are verified separately in the law tests.

    use crate::common::*;
    use super::life_common::*;

    type Params = Vec<(&'static str, Value)>;

    /// `(kind, key, option, operating hours per year, design life in years)`.
    const PRESET_ROWS: &[(&str, &str, &str, f64, f64)] = &[
        ("ctl_life_aging", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_aging", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_aging", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_aging", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_aging", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_alt", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_alt", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_alt", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_alt", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_battery", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_battery", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_battery", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_battery", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_battery", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_bearing", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_bearing", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_bearing", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_bearing", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_bearing", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_bondwire", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_bondwire", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_bondwire", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_bondwire", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_bondwire", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_capacitor", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_capacitor", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_capacitor", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_capacitor", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_crack", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_crack", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_crack", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_crack", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_crack", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_creep", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_creep", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_creep", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_creep", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_creep", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_fatigue", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_fatigue", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_fatigue", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_fatigue", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_fatigue", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_gear", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_gear", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_gear", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_gear", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_gear", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_mission", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_mission", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_mission", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_mission", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_power_module", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_power_module", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_power_module", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_power_module", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_semiconductor", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_semiconductor", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_semiconductor", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_semiconductor", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_solder", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_solder", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_solder", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_solder", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_solder", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
        ("ctl_life_wear", "operating_preset", "24/7 Continuous (8760 h/yr)", 8760.0, 10.0),
        ("ctl_life_wear", "operating_preset", "Aerospace / Mission (1500 h/yr)", 1500.0, 20.0),
        ("ctl_life_wear", "operating_preset", "Automotive EV (800 h/yr)", 800.0, 15.0),
        ("ctl_life_wear", "operating_preset", "Industrial 1-Shift (2000 h/yr)", 2000.0, 15.0),
        ("ctl_life_wear", "operating_preset", "User preset (from library / JSON)", 3200.0, 9.0),
    ];

    /// Inline projection preset used by the `"User preset (from library / JSON)"` rows.
    const USER_PRESET_JSON: &str = "{\"name\":\"user\",\"op_hours_per_year\":3200.0,\"design_life_years\":9.0}";

    /// `(kind, key, option)` rows of the final-period window.
    const LAST_ROWS: &[(&str, &str, &str)] = &[
        ("ctl_life_aging", "window_mode", "Last steady-state period"),
        ("ctl_life_alt", "window_mode", "Last steady-state period"),
        ("ctl_life_battery", "window_mode", "Last steady-state period"),
        ("ctl_life_bearing", "window_mode", "Last steady-state period"),
        ("ctl_life_bondwire", "window_mode", "Last steady-state period"),
        ("ctl_life_creep", "window_mode", "Last steady-state period"),
        ("ctl_life_fatigue", "window_mode", "Last steady-state period"),
        ("ctl_life_gear", "window_mode", "Last steady-state period"),
        ("ctl_life_solder", "window_mode", "Last steady-state period"),
        ("ctl_life_wear", "window_mode", "Last steady-state period"),
    ];

    /// `(kind, key, option)` rows of the startup + steady-state window.
    const START_ROWS: &[(&str, &str, &str)] = &[
        ("ctl_life_aging", "window_mode", "Startup + steady state"),
        ("ctl_life_alt", "window_mode", "Startup + steady state"),
        ("ctl_life_battery", "window_mode", "Startup + steady state"),
        ("ctl_life_bearing", "window_mode", "Startup + steady state"),
        ("ctl_life_bondwire", "window_mode", "Startup + steady state"),
        ("ctl_life_capacitor", "window_mode", "Startup + steady state"),
        ("ctl_life_crack", "window_mode", "Startup + steady state"),
        ("ctl_life_creep", "window_mode", "Startup + steady state"),
        ("ctl_life_fatigue", "window_mode", "Startup + steady state"),
        ("ctl_life_gear", "window_mode", "Startup + steady state"),
        ("ctl_life_power_module", "window_mode", "Startup + steady state"),
        ("ctl_life_semiconductor", "window_mode", "Startup + steady state"),
        ("ctl_life_solder", "window_mode", "Startup + steady state"),
        ("ctl_life_wear", "window_mode", "Startup + steady state"),
    ];

    /// `(kind, key, option)` rows of the temperature unit.
    const UNIT_ROWS: &[(&str, &str, &str)] = &[
        ("ctl_life_aging", "t_unit", "K"),
        ("ctl_life_alt", "t_unit", "K"),
        ("ctl_life_alt", "t_unit", "°C"),
        ("ctl_life_battery", "t_unit", "K"),
        ("ctl_life_battery", "t_unit", "°C"),
        ("ctl_life_bondwire", "t_unit", "K"),
        ("ctl_life_capacitor", "t_unit", "K"),
        ("ctl_life_capacitor", "t_unit", "°C"),
        ("ctl_life_creep", "t_unit", "K"),
        ("ctl_life_creep", "t_unit", "°C"),
        ("ctl_life_power_module", "t_unit", "K"),
        ("ctl_life_power_module", "t_unit", "°C"),
        ("ctl_life_semiconductor", "t_unit", "K"),
        ("ctl_life_semiconductor", "t_unit", "°C"),
        ("ctl_life_solder", "t_unit", "K"),
        ("ctl_life_solder", "t_unit", "°C"),
        ("ctl_life_wear", "t_unit", "K"),
        ("ctl_life_wear", "t_unit", "°C"),
    ];

    /// Signals of the projection runs: `window` adds an elevated startup transient in the first 16 s period.
    fn add_signals(bld: &mut B, window: bool) {
        let (s, tc, tcr, ld, cur, tq, fw) = if window {
            (
                periodic_pulse(50e6, 250e6, 100e6),
                periodic_pulse(50.0, 110.0, 30.0),
                periodic_pulse(630.0, 670.0, 30.0),
                periodic_pulse(6000.0, 10000.0, 3000.0),
                periodic_pulse(0.5, 3.5, 4.0),
                periodic_pulse(100.0, 200.0, 100.0),
                periodic_pulse(300.0, 700.0, 400.0),
            )
        } else {
            (
                periodic_pulse(50e6, 250e6, 0.0),
                periodic_pulse(50.0, 110.0, 0.0),
                "650.0".to_string(),
                "8000.0".to_string(),
                "2.0".to_string(),
                "150.0".to_string(),
                "500.0".to_string(),
            )
        };
        add_signal(bld, "Stress", 0.0, &s);
        add_signal(bld, "TempC", 40.0, &tc);
        add_signal(bld, "TempCr", 80.0, &tcr);
        add_signal(bld, "LoadN", 120.0, &ld);
        add_signal(bld, "CurrA", 160.0, &cur);
        add_signal(bld, "Torque", 200.0, &tq);
        add_signal(bld, "ForceW", 240.0, &fw);
    }

    /// Attributes that make `kind` evaluate on the signals of [`add_signals`].
    fn baseline(kind: &str, window: bool) -> Params {
        match kind {
            "ctl_life_fatigue" => vec![("meas", txt("Stress | out"))],
            "ctl_life_solder" => {
                vec![("meas", txt("TempC | out")), ("t_unit", ch("°C")), ("mission_cycles_per_day", n(24.0))]
            }
            "ctl_life_bondwire" => {
                vec![("meas", txt("TempC | out")), ("t_unit", ch("°C")), ("model", ch("Bayerer (CIPS 2008)"))]
            }
            "ctl_life_aging" => vec![("meas", txt("TempC | out")), ("t_unit", ch("°C"))],
            "ctl_life_bearing" => vec![("meas", txt("LoadN | out")), ("c_dyn", n(50000.0)), ("rpm", n(1500.0))],
            "ctl_life_battery" => {
                vec![("meas", txt("CurrA | out")), ("t_meas", txt("TempC | out")), ("t_unit", ch("°C"))]
            }
            "ctl_life_alt" => {
                vec![("meas", txt("TempC | out")), ("t_unit", ch("°C")), ("t_use_c", n(40.0)), ("ea_ev", n(0.70))]
            }
            "ctl_life_power_module" => {
                let mut v: Params = vec![("meas", txt("TempC | out")), ("t_unit", ch("°C")), ("cycles_per_day", n(24.0))];
                if window {
                    // fixed t_on: the periodic closure of the final period and the plain closure of the hand-cut window
                    // split the half cycles differently, which would change an automatically extracted pulse width
                    v.extend([("auto_ton", b(false)), ("t_on", n(8.0))]);
                }
                v
            }
            "ctl_life_semiconductor" => vec![("meas", txt("TempC | out")), ("t_unit", ch("°C")), ("v_const", n(15.0))],
            "ctl_life_capacitor" => vec![("meas", txt("TempC | out")), ("t_unit", ch("°C")), ("tau_th", n(0.0))],
            "ctl_life_creep" => {
                vec![("meas", txt("Stress | out")), ("t_meas", txt("TempCr | out")), ("t_unit", ch("°C"))]
            }
            "ctl_life_crack" => {
                vec![("meas", txt("Stress | out")), ("geometry", ch("Infinite plate (Y = 1.0)")), ("dk_th", n(0.0))]
            }
            "ctl_life_gear" => vec![("meas", txt("Torque | out")), ("rpm", n(1500.0))],
            "ctl_life_wear" => vec![("meas", txt("ForceW | out")), ("v_const", n(2.0))],
            other => panic!("no baseline for {other}"),
        }
    }

    /// Adds monitor `name` of `kind` with its baseline attributes and `extra`; the mission combiner gets an aging
    /// monitor `<name>_tgt` carrying the same `extra` as its target.
    fn add_monitor(bld: &mut B, kind: &str, name: &str, y: f32, extra: &[(&'static str, Value)], window: bool) {
        if kind == "ctl_life_mission" {
            let tgt = format!("{name}_tgt");
            let mut tp = baseline("ctl_life_aging", window);
            tp.extend(extra.iter().cloned());
            bld.add("ctl_life_aging", &tgt, 240.0, y, &tp);
            let mut mp: Params = vec![("target_monitor", txt(&tgt)), ("case_weights", txt("1.0"))];
            mp.extend(extra.iter().cloned());
            bld.add(kind, name, 480.0, y, &mp);
        } else {
            let mut prm = baseline(kind, window);
            prm.extend(extra.iter().cloned());
            bld.add(kind, name, 240.0, y, &prm);
        }
    }

    fn sorted_kinds(rows: impl Iterator<Item = &'static str>) -> Vec<&'static str> {
        let mut kinds: Vec<&'static str> = rows.collect();
        kinds.sort();
        kinds.dedup();
        kinds
    }

    #[test]
    fn operating_preset_sets_hours_per_year_and_design_life() {
        let mut bld = B::new("life_operating_preset_options", "");
        add_signals(&mut bld, false);
        let mut y = 0.0_f32;
        for kind in sorted_kinds(PRESET_ROWS.iter().map(|r| r.0)) {
            add_monitor(&mut bld, kind, &format!("Ref_{kind}"), y, &[], false);
            y += 40.0;
        }
        for (i, &(kind, key, option, _, _)) in PRESET_ROWS.iter().enumerate() {
            let mut extra: Params = vec![(key, ch(option))];
            if option.starts_with("User preset") {
                extra.push(("preset_json", txt(USER_PRESET_JSON)));
            }
            add_monitor(&mut bld, kind, &format!("Row{i}"), y, &extra, false);
            y += 40.0;
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 16.0, 0.25);
        let res = run_life(&p);

        for (i, &(kind, _key, option, hours, design)) in PRESET_ROWS.iter().enumerate() {
            let row = format!("Row{i}");
            let reference = format!("Ref_{kind}");
            let (t_key, life_key, margin_basis) = if kind == "ctl_life_alt" {
                ("projected field operating time", "projected field operating life", "B10 field life (yr)")
            } else {
                ("estimated operating time", "estimated operating life", "estimated operating life")
            };
            let label = format!("{kind} / {option}");
            // the operating time is a property of the load history, not of the duty preset
            assert_rel_close(metric(&res, &row, t_key), metric(&res, &reference, t_key), 1e-11, &format!("{label}: T_h"));
            // projected life in years scales with 1 / H: L_yr(H) = L_yr(8760) x 8760 / H
            let ratio = metric(&res, &row, life_key) / metric(&res, &reference, life_key);
            assert_rel_close(ratio, 8760.0 / hours, 1e-11, &format!("{label}: L_yr ratio to 24/7 default"));
            // design life margin = life in years / design life
            assert_rel_close(
                metric(&res, &row, "life margin"),
                metric(&res, &row, margin_basis) / design,
                1e-11,
                &format!("{label}: life margin"),
            );
        }
    }

    /// Keys compared between a final-period window and the hand-cut window.
    fn window_keys(kind: &str) -> &'static [&'static str] {
        if kind == "ctl_life_alt" {
            &["mean acceleration factor", "simulated duration", "equivalent field time"]
        } else {
            &["damage rate", "estimated operating time", "damage"]
        }
    }

    /// Model with the 48 s three-period signals and, per kind, the hand-cut `Cut_<kind>` (`t_skip = 32 s`) and the
    /// full-run `Full_<kind>` monitors.
    fn window_model(rows: &[(&'static str, &'static str, &'static str)]) -> B {
        let mut bld = B::new("life_window_options", "");
        add_signals(&mut bld, true);
        let mut y = 0.0_f32;
        for kind in sorted_kinds(rows.iter().map(|r| r.0)) {
            add_monitor(&mut bld, kind, &format!("Cut_{kind}"), y, &[("t_skip", n(32.0))], true);
            y += 40.0;
            add_monitor(&mut bld, kind, &format!("Full_{kind}"), y, &[("t_skip", n(0.0))], true);
            y += 40.0;
        }
        bld
    }

    #[test]
    fn last_steady_state_period_window_matches_the_hand_cut_final_period() {
        let mut bld = window_model(LAST_ROWS);
        let mut y = 1000.0_f32;
        for (i, &(kind, key, option)) in LAST_ROWS.iter().enumerate() {
            let extra: Params = vec![(key, ch(option)), ("t_skip", n(0.0)), ("cycle_period", n(16.0))];
            add_monitor(&mut bld, kind, &format!("Last{i}"), y, &extra, true);
            y += 40.0;
        }
        let mut p = bld.p;
        // dyadic step: t = 32 s and 48 s are exact binary grid points
        fixed_transient(&mut p, 48.0, 0.125);
        let res = run_life(&p);
        for (i, &(kind, _key, option)) in LAST_ROWS.iter().enumerate() {
            let tol = if kind == "ctl_life_crack" { 1e-5 } else { 1e-9 };
            for &k in window_keys(kind) {
                let last = metric(&res, &format!("Last{i}"), k);
                let cut = metric(&res, &format!("Cut_{kind}"), k);
                assert!(last > 0.0 && cut > 0.0, "{kind} / {option}: {k} must be positive (last {last}, cut {cut})");
                assert_rel_close(last, cut, tol, &format!("{kind} / {option}: {k} vs hand-cut final period"));
                // and the final period is not the full run (which contains the elevated startup transient)
                let full = metric(&res, &format!("Full_{kind}"), k);
                assert!(
                    (last - full).abs() > 1e-6 * full.abs(),
                    "{kind} / {option}: {k} of the final period must differ from the full run ({last} vs {full})"
                );
            }
        }
    }

    /// Monitors whose damage is a time integral of the window, so that the startup damage is the difference of the
    /// full-run and final-period damage.
    const ADDITIVE_KINDS: &[&str] = &["ctl_life_aging", "ctl_life_creep", "ctl_life_wear", "ctl_life_bearing"];

    #[test]
    fn startup_plus_steady_state_window_spends_the_startup_damage_once() {
        let mut bld = window_model(START_ROWS);
        let mut y = 1000.0_f32;
        for (i, &(kind, key, option)) in START_ROWS.iter().enumerate() {
            let extra: Params = vec![(key, ch(option)), ("t_skip", n(0.0)), ("cycle_period", n(16.0))];
            add_monitor(&mut bld, kind, &format!("Start{i}"), y, &extra, true);
            y += 40.0;
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 48.0, 0.125);
        let res = run_life(&p);
        for (i, &(kind, _key, option)) in START_ROWS.iter().enumerate() {
            let (start, cut, full) = (format!("Start{i}"), format!("Cut_{kind}"), format!("Full_{kind}"));
            let label = format!("{kind} / {option}");
            if kind == "ctl_life_alt" {
                // no damage: the window holds the final period only, so the acceleration factor is that of the hand cut
                let (a_start, a_cut, a_full) = (
                    metric(&res, &start, "mean acceleration factor"),
                    metric(&res, &cut, "mean acceleration factor"),
                    metric(&res, &full, "mean acceleration factor"),
                );
                assert_rel_close(a_start, a_cut, 1e-9, &format!("{label}: acceleration factor of the final period"));
                assert!((a_start - a_full).abs() > 1e-6 * a_full, "{label}: must differ from the full run");
                continue;
            }
            let (t_start, t_cut, t_full) = (
                metric(&res, &start, "estimated operating time"),
                metric(&res, &cut, "estimated operating time"),
                metric(&res, &full, "estimated operating time"),
            );
            // the startup damage D_s leaves a budget 1 - D_s for the repeating period: T = (1 - D_s) T_ss <= T_ss
            crate::common::measure(&format!("startup_budget_{kind}"), 1.0 - t_start / t_cut, f64::NAN);
            // the elevated startup transient spends a positive part of the budget (observed 2e-9 for fatigue up to 2.5e-2 for creep)
            assert!(t_start < t_cut * (1.0 - 1e-12), "{label}: T {t_start} must be below T_ss {t_cut}");
            assert!((t_start - t_full).abs() > 1e-6 * t_full, "{label}: must differ from the full run ({t_full})");
            if ADDITIVE_KINDS.contains(&kind) {
                let d_s = metric(&res, &full, "damage") - metric(&res, &cut, "damage");
                assert!(d_s > 0.0, "{label}: the startup period must carry damage ({d_s})");
                assert_rel_close(t_start, (1.0 - d_s) * t_cut, 1e-9, &format!("{label}: T = (1 - D_s) T_ss"));
            }
        }
    }

    /// Signals of the unit runs: the same histories in °C and in K.
    fn add_unit_signals(bld: &mut B) {
        add_signal(bld, "TempC", 0.0, &periodic_pulse(50.0, 110.0, 0.0));
        add_signal(bld, "TempK", 40.0, &periodic_pulse(50.0 + 273.15, 110.0 + 273.15, 0.0));
        add_signal(bld, "TcC", 80.0, &periodic_pulse(40.0, 70.0, 0.0));
        add_signal(bld, "TcK", 120.0, &periodic_pulse(40.0 + 273.15, 70.0 + 273.15, 0.0));
        add_signal(bld, "TempCrC", 160.0, "650.0");
        add_signal(bld, "TempCrK", 200.0, "923.15");
        add_signal(bld, "TempWC", 240.0, "60.0");
        add_signal(bld, "TempWK", 280.0, "333.15");
        add_signal(bld, "Stress", 320.0, "100e6");
        add_signal(bld, "CurrA", 360.0, "2.0");
        add_signal(bld, "Press", 400.0, "5000.0");
    }

    /// Attributes of `kind` fed with the temperature history in `celsius` or kelvin and declared in `unit`.
    fn unit_params(kind: &str, celsius: bool, unit: &'static str) -> Params {
        let s = |c: &str| txt(&format!("{c}{} | out", if celsius { "C" } else { "K" }));
        match kind {
            "ctl_life_solder" => vec![("meas", s("Temp")), ("t_unit", ch(unit)), ("mission_cycles_per_day", n(24.0))],
            "ctl_life_bondwire" => vec![("meas", s("Temp")), ("t_unit", ch(unit)), ("model", ch("Bayerer (CIPS 2008)"))],
            "ctl_life_aging" => vec![("meas", s("Temp")), ("t_unit", ch(unit))],
            "ctl_life_battery" => vec![("meas", txt("CurrA | out")), ("t_meas", s("Temp")), ("t_unit", ch(unit))],
            "ctl_life_alt" => vec![("meas", s("Temp")), ("t_unit", ch(unit)), ("t_use_c", n(40.0)), ("ea_ev", n(0.70))],
            "ctl_life_power_module" => {
                vec![("meas", s("Temp")), ("t_c_meas", s("Tc")), ("t_unit", ch(unit)), ("cycles_per_day", n(24.0))]
            }
            "ctl_life_semiconductor" => vec![("meas", s("Temp")), ("t_unit", ch(unit)), ("v_const", n(15.0))],
            "ctl_life_capacitor" => {
                vec![("meas", s("Temp")), ("t_unit", ch(unit)), ("preset", ch("MKP Film")), ("tau_th", n(0.0))]
            }
            "ctl_life_creep" => vec![("meas", txt("Stress | out")), ("t_meas", s("TempCr")), ("t_unit", ch(unit))],
            "ctl_life_wear" => vec![
                ("meas", txt("Press | out")),
                ("model", ch("Cavitation erosion (Knapp / Franc-Michel)")),
                ("t_meas", s("TempW")),
                ("t_unit", ch(unit)),
                ("v_const", n(25.0)),
            ],
            other => panic!("no unit baseline for {other}"),
        }
    }

    /// Metric compared between unit variants, and whether it depends on the absolute temperature.
    fn unit_metric(kind: &str) -> (&'static str, bool) {
        match kind {
            "ctl_life_alt" => ("mean acceleration factor", true),
            "ctl_life_power_module" => ("estimated operating life", true),
            "ctl_life_wear" => ("erosion depth", true),
            "ctl_life_battery" => ("life", false),
            _ => ("life", true),
        }
    }

    #[test]
    fn temperature_unit_options_agree_and_differ_from_a_wrong_unit() {
        let mut bld = B::new("life_t_unit_options", "");
        add_unit_signals(&mut bld);
        let mut y = 0.0_f32;
        for (i, &(kind, key, option)) in UNIT_ROWS.iter().enumerate() {
            // the row: the history in the unit of the option; `other`: the same history in the opposite unit
            let celsius = option == "°C";
            let (other_unit, wrong_unit): (&'static str, &'static str) = if celsius { ("K", "K") } else { ("°C", "°C") };
            let mut row = unit_params(kind, celsius, if celsius { "°C" } else { "K" });
            // the row's option is set from the table, so that the literals of the row are the ones exercised
            row.retain(|(k, _)| *k != key);
            row.push((key, ch(option)));
            bld.add(kind, &format!("Row{i}"), 240.0, y, &row);
            bld.add(kind, &format!("Other{i}"), 440.0, y, &unit_params(kind, !celsius, other_unit));
            // the Celsius history declared as kelvin (or the kelvin history declared as Celsius)
            bld.add(kind, &format!("Wrong{i}"), 640.0, y, &unit_params(kind, celsius, wrong_unit));
            y += 40.0;
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 16.0, 0.25);
        let res = run_life(&p);
        for (i, &(kind, _key, option)) in UNIT_ROWS.iter().enumerate() {
            let (k, depends) = unit_metric(kind);
            let label = format!("{kind} / {option}");
            let row = metric(&res, &format!("Row{i}"), k);
            let other = metric(&res, &format!("Other{i}"), k);
            assert!(row.is_finite() && row > 0.0, "{label}: {k} must be positive, got {row}");
            assert_rel_close(row, other, 1e-11, &format!("{label}: {k}, same history in the opposite unit"));
            if depends {
                // a wrongly declared unit shifts the temperature by 273.15 K and must change the result (or make it unlimited)
                let wrong = opt_metric(&res, &format!("Wrong{i}"), k);
                let differs = wrong.map_or(true, |w| (w - row).abs() > 1e-3 * row.abs());
                assert!(differs, "{label}: a wrong unit must change {k} ({wrong:?} vs {row})");
            }
        }
    }
}
