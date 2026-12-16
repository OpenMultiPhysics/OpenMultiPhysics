//! The SPICE netlist of an example carries the component attributes and the wiring.
//!
//! The netlist leaves the program for other circuit simulators, so a card whose value differs from the
//! attribute (a unit slip, a swapped node, a dropped source parameter) is a different circuit with no
//! warning. Reference: the attributes of the `el_rc_step` example (R = 1 kOhm, C = 1 uF, pulse source)
//! and its wiring (V1+ - R1 - C1 - ground, V1- on ground). All values (including those outside
//! `1e-3..1e6`) are printed with full double round-trip precision, and Step sources emit strictly
//! increasing PWL timestamps without duplicate `t = 0` entries. Node numbers are the exporter's own labels, so only
//! the connectivity (equal and unequal labels, ground = "0") is compared.
//! The source is checked against the pulse attributes (`v1 v2 delay rise fall width period`); a rise
//! or fall time of zero is exported as 1e-12 s, the exporter's documented floor, and a zero period as
//! ten times the pulse length plus the longer of the end time and 1 s.

use crate::common::*;
use omp::export::{SpiceOptions, export_spice_to_string};

fn attr(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).and_then(|c| c.params.get(key)) {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} is {other:?}, expected a number"),
    }
}

fn card(net: &str, name: &str) -> Vec<String> {
    net.lines()
        .find(|l| l.starts_with(&format!("{name} ")))
        .unwrap_or_else(|| panic!("no card {name} in:\n{net}"))
        .split_whitespace()
        .map(String::from)
        .collect()
}

fn check(tok: &str, want: f64, what: &str) {
    let got: f64 = tok.parse().unwrap_or_else(|e| panic!("{what}: {tok:?} is not a number ({e})"));
    let err = if want == 0.0 { got.abs() } else { ((got - want) / want).abs() };
    assert!(err <= 1e-15, "{what}: card says {got:e}, attribute is {want:e}, error {err:.3e} > 1e-15");
}

#[test]
fn rc_step_netlist_values_and_wiring_follow_the_attributes() {
    let p = demo_id("el_rc_step");
    let (net, n_dev) = export_spice_to_string(&p, &SpiceOptions::default()).expect("spice export");
    assert_eq!(n_dev, 3, "devices exported (V1, R1, C1)");
    let (v, r, c) = (card(&net, "V1"), card(&net, "R1"), card(&net, "C1"));
    // passive values
    check(&r[3], attr(&p, "R1", "r"), "R1");
    check(&c[3], attr(&p, "C1", "c"), "C1");
    // wiring: V1+ = R1 first node, R1 second node = C1 first node, V1- = C1- = ground
    assert_eq!(v[2], "0", "V1 minus must be on ground: {v:?}");
    assert_eq!(c[2], "0", "C1 minus must be on ground: {c:?}");
    assert_eq!(v[1], r[1], "V1+ and R1 first node: {v:?} / {r:?}");
    assert_eq!(r[2], c[1], "R1 second node and C1 first node: {r:?} / {c:?}");
    assert!(
        v[1] != "0" && r[2] != "0" && v[1] != r[2],
        "supply and output nodes must be distinct and not ground: {v:?} {r:?}"
    );
    // pulse source parameters, in the order of the SPICE PULSE card
    let open =
        v.iter().position(|t| t.starts_with("PULSE(")).unwrap_or_else(|| panic!("V1 is not a PULSE source: {v:?}"));
    let args: Vec<String> = v[open..]
        .join(" ")
        .trim_start_matches("PULSE(")
        .split(')')
        .next()
        .unwrap()
        .split_whitespace()
        .map(String::from)
        .collect();
    assert_eq!(args.len(), 7, "PULSE needs 7 arguments: {args:?}");
    let a = |k: &str| attr(&p, "V1", k);
    let floor = 1e-12;
    let (delay, rise, fall, width, period) =
        (a("delay"), a("rise").max(floor), a("fall").max(floor), a("width"), a("period"));
    let per = if period > 0.0 { period } else { (delay + rise + width + fall + p.study.t_end.max(1.0)) * 10.0 };
    for (tok, want, what) in [
        (&args[0], a("v1"), "v1"),
        (&args[1], a("v2"), "v2"),
        (&args[2], delay, "delay"),
        (&args[3], rise, "rise"),
        (&args[4], fall, "fall"),
        (&args[5], width, "width"),
        (&args[6], per, "period"),
    ] {
        check(tok, want, &format!("V1 pulse {what}"));
    }
}

/// The values the exporter prints must make the same circuit when read back: the time constant
/// R*C of the card values equals the attribute product within the printing tolerance.
#[test]
fn time_constant_from_cards_equals_attribute_product() {
    let p = demo_id("el_rc_step");
    let (net, _) = export_spice_to_string(&p, &SpiceOptions::default()).unwrap();
    let r: f64 = card(&net, "R1")[3].parse().unwrap();
    let c: f64 = card(&net, "C1")[3].parse().unwrap();
    let tau = attr(&p, "R1", "r") * attr(&p, "C1", "c");
    assert_rel_close(r * c, tau, 1e-15, "tau from the cards");
}

#[test]
fn spice_preserves_full_precision_and_no_duplicate_pwl_t0() {
    let mut p = demo_id("el_rc_step");
    let r_val = 1.234567890123e7;
    let c_val = 4.712345678901e-12;
    for comp in &mut p.components {
        if comp.name == "R1" {
            comp.params.insert("r".into(), Value::Num(r_val));
        } else if comp.name == "C1" {
            comp.params.insert("c".into(), Value::Num(c_val));
        } else if comp.name == "V1" {
            comp.params.insert("wave".into(), Value::Choice("Function".into()));
            comp.params.insert("fn".into(), Value::Func(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: 5.0 }));
        }
    }
    let (net, _) = export_spice_to_string(&p, &SpiceOptions::default()).unwrap();
    check(&card(&net, "R1")[3], r_val, "high-resistance full precision");
    check(&card(&net, "C1")[3], c_val, "picofarad full precision");
    let v_line = net.lines().find(|l| l.starts_with("V1 ")).unwrap();
    let pwl = v_line
        .split("PWL(")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .unwrap_or_else(|| panic!("expected PWL on V1: {v_line}"));
    let toks: Vec<f64> = pwl.split_whitespace().map(|t| t.parse::<f64>().unwrap()).collect();
    assert_eq!(toks.len() % 2, 0, "PWL must be time-value pairs: {pwl}");
    assert_eq!(toks.len(), 4, "Step with t0=0 must have 2 PWL points, not duplicate t=0: {pwl}");
    assert!(toks[0] == 0.0 && toks[2] > toks[0], "PWL times must be strictly increasing: {pwl}");
}
