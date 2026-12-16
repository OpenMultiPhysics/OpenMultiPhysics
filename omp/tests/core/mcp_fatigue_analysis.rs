//! `fatigue_analysis` through the tool layer: rainflow counting of a result channel and Basquin S-N damage.
//!
//! Load: a 100 V, 50 Hz sine across a 10 ohm resistor for 0.4 s (20 periods), scaled by 2.8e6 Pa/V so the channel
//! `R1 | voltage` becomes a stress history of amplitude 280 MPa (range 560 MPa). Rainflow on a sine of n periods that starts
//! at zero counts 2n half cycles of the full range minus the leading and trailing quarter, that is 20.5 cycles in total,
//! 19.5 of them at the full amplitude and the remainder smaller.
//!
//! Basquin with the tool defaults (sf = 900 MPa, b = -0.09): 2 N_f = (sa / sf)^(1/b), so N_f = 0.5 (280/900)^(-1/0.09)
//! = 2.154e5 cycles at the largest cycle. Damage D = sum n_i / N_i; the full-amplitude cycles alone give 19.5 / N_f = 9.05e-5,
//! and the smaller cycles add a negligible amount because N grows as sa^(-11.1). The damage rate is D / 0.4 s in 1/h and the
//! life is its inverse. Tolerance 2 % on damage (the smaller cycles), 0.1 % on N_f (closed form).
//! With an endurance limit above the amplitude (300 MPa) no cycle damages.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

/// Value of the line "  <key>: <number> <unit>".
fn field(text: &str, key: &str) -> f64 {
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with(&format!("{key}: ")))
        .unwrap_or_else(|| panic!("no '{key}' line in:\n{text}"));
    line.split_once(": ")
        .unwrap()
        .1
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap_or_else(|_| panic!("number in '{line}'"))
}

fn sine_model() -> Local {
    let l = Local::new();
    ok(&l, "new_model", json!({}));
    ok(
        &l,
        "add_component",
        json!({"kind": "el_vsource", "name": "V1", "x": 80, "y": 120, "params": {"wave": "Sine", "amp": 100, "freq": 50}}),
    );
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R1", "x": 260, "y": 60, "params": {"r": 10}}));
    ok(&l, "add_component", json!({"kind": "el_ground", "name": "GND", "x": 260, "y": 220}));
    let link = |a: &str, ia: &str, b: &str, ib: &str| json!({"a": a, "interface_a": ia, "b": b, "interface_b": ib});
    ok(
        &l,
        "connect",
        json!({"links": [link("V1", "p", "R1", "p"), link("R1", "n", "GND", "p"), link("V1", "n", "GND", "p")]}),
    );
    ok(&l, "set_study", json!({"kind": "transient", "t_end": 0.4, "dt": 1e-4, "out_dt": 1e-4}));
    l
}

#[test]
fn rainflow_basquin_damage_matches_closed_form() {
    let l = sine_model();
    // before any run there is nothing to analyze
    let e = call(&l, "fatigue_analysis", json!({"channel": "R1 | voltage", "scale": 2.8e6})).unwrap_err();
    assert!(e.contains("no results yet; run_study first"), "{e}");

    ok(&l, "run_study", json!({}));
    let t = ok(&l, "fatigue_analysis", json!({"channel": "R1 | voltage", "scale": 2.8e6}));
    assert!(t.starts_with("fatigue of 'R1 | voltage' by Rainflow + S-N (time history) (case 0):"), "{t}");

    let n_f = 0.5 * (280.0f64 / 900.0).powf(-1.0 / 0.09);
    let got = field(&t, "cycles to failure at the largest cycle");
    assert!((got - n_f).abs() < 1e-3 * n_f, "N_f {got} vs {n_f}");
    assert!((field(&t, "max stress amplitude") - 2.8e8).abs() < 1e-3 * 2.8e8, "{t}");
    assert!((field(&t, "max stress range") - 5.6e8).abs() < 2e-3 * 5.6e8, "{t}");
    let cycles = field(&t, "cycles counted");
    assert!((cycles - 20.5).abs() < 0.51, "cycles {cycles}");

    let d = field(&t, "damage");
    let d_ref = 19.5 / n_f;
    assert!((d - d_ref).abs() < 0.02 * d_ref, "damage {d} vs {d_ref}");
    let rate = field(&t, "damage rate");
    assert!((rate - d / 0.4 * 3600.0).abs() < 1e-3 * rate, "rate {rate}");
    let life_h = field(&t, "life");
    assert!((life_h * rate - 1.0).abs() < 1e-3, "life {life_h} h x rate {rate} 1/h");
}

#[test]
fn endurance_limit_above_the_amplitude_gives_no_damage() {
    let l = sine_model();
    ok(&l, "run_study", json!({}));
    let t = ok(&l, "fatigue_analysis", json!({"channel": "R1 | voltage", "scale": 2.8e6, "se": 300e6}));
    assert_eq!(field(&t, "damage"), 0.0, "{t}");
    assert!(t.contains("unlimited life"), "{t}");
}

#[test]
fn doubling_the_stress_multiplies_damage_by_the_basquin_power() {
    let l = sine_model();
    ok(&l, "run_study", json!({}));
    let d1 = field(&ok(&l, "fatigue_analysis", json!({"channel": "R1 | voltage", "scale": 1.4e6})), "damage");
    let d2 = field(&ok(&l, "fatigue_analysis", json!({"channel": "R1 | voltage", "scale": 2.8e6})), "damage");
    // N ~ sa^(1/b), so D ~ sa^(-1/b) = sa^(1/0.09); the factor for a doubled amplitude is 2^(1/0.09)
    let expected = 2f64.powf(1.0 / 0.09);
    assert!((d2 / d1 / expected - 1.0).abs() < 0.03, "ratio {} vs {expected}", d2 / d1);
}

#[test]
fn bad_arguments_name_the_valid_choices() {
    let l = sine_model();
    ok(&l, "run_study", json!({}));
    let e = call(&l, "fatigue_analysis", json!({"channel": "R1 | voltage", "method": "foo"})).unwrap_err();
    assert!(e.contains("unknown method 'foo' (rainflow, dirlik, narrow_band, tovo_benasciutti, steinberg)"), "{e}");
    let e = call(&l, "fatigue_analysis", json!({"channel": "nothing"})).unwrap_err();
    assert!(e.contains("channel 'nothing' not found or ambiguous"), "{e}");
    let e = call(&l, "fatigue_analysis", json!({"channel": "R1 | voltage", "b": 0.1})).unwrap_err();
    assert!(e.contains("Basquin needs sf > 0 and b < 0"), "{e}");
    let e = call(&l, "fatigue_analysis", json!({"channel": "R1 | voltage", "case": 3})).unwrap_err();
    assert!(e.contains("no results for case 3; cases with results: 0"), "{e}");
    let e = call(&l, "fatigue_analysis", json!({})).unwrap_err();
    assert!(e.contains("missing required argument 'channel'"), "{e}");
}
