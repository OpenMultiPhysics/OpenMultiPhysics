//! Scientific-notation input of numbers and the limits of the time step (≥ 1e-8 s, never negative).

mod common;
use common::*;
use omp::model::{fmt_sci, parse_sci, MIN_TIME_STEP};
use omp::validate::validate;

fn errors(p: &Project) -> Vec<String> {
    validate(p).into_iter().filter(|i| i.error).map(|i| i.text(p)).collect()
}

#[test]
fn scientific_notation_is_parsed_and_printed() {
    for (s, v) in [("1e-6", 1e-6), ("2.5E-8", 2.5e-8), ("1e+3", 1e3), ("0.001", 1e-3), (" 5 ", 5.0), ("1x10^-6", 1e-6), ("2.5×10^3", 2500.0), ("−1e-3", -1e-3), ("1e-8", 1e-8)] {
        let p = parse_sci(s).unwrap_or_else(|| panic!("{s}"));
        assert!(rel(p, v) < 1e-12, "{s}: {p}");
    }
    for s in ["", "abc", "1e", "nan", "inf", "1e999", "x10^3"] {
        assert!(parse_sci(s).is_none(), "{s}");
    }
    // formatting round-trips and keeps tiny values visible
    for v in [1e-8, 2.5e-7, 1e-6, 0.001, 0.5, 12.0, 99999.0, 1e5, 3.3e9, 0.1 + 0.2] {
        let t = fmt_sci(v);
        assert!(rel(parse_sci(&t).unwrap(), v) < 1e-8, "{v} → {t}");
    }
    assert_eq!(fmt_sci(1e-6), "1e-6");
    assert_eq!(fmt_sci(1e-8), "1e-8");
    assert_eq!(fmt_sci(0.5), "0.5");
}

#[test]
fn time_step_limits() {
    assert_eq!(MIN_TIME_STEP, 1e-8);
    let mut p = demo_id("el_rc_step");
    assert!(errors(&p).is_empty());
    // 1e-8 is the smallest accepted step
    p.study.dt = 1e-8;
    p.study.out_dt = 1e-6;
    assert!(errors(&p).iter().all(|e| !e.contains("time step")), "{:?}", errors(&p));
    for bad in [9e-9, 1e-9, 0.0, -1e-6, f64::NAN] {
        p.study.dt = bad;
        assert!(errors(&p).iter().any(|e| e.contains("time step")), "dt = {bad}");
    }
    p.study.dt = 1e-6;
    for bad in [-1e-3, 0.0, 1e-9] {
        p.study.out_dt = bad;
        assert!(errors(&p).iter().any(|e| e.contains("output interval")), "out_dt = {bad}");
    }
    // circuit time step and sampling time: 0 (automatic) or ≥ 1e-8
    let mut b = B::new("x", "");
    let st = b.add("el_setup", "Setup", 0.0, 0.0, &[("step", n(-1e-6))]);
    b.add("el_ground", "GND", 100.0, 0.0, &[]);
    assert!(errors(&b.p).iter().any(|e| e.contains("circuit time step")));
    b.p.comp_mut(st).unwrap().params.insert("step".into(), n(1e-9));
    assert!(errors(&b.p).iter().any(|e| e.contains("circuit time step")));
    b.p.comp_mut(st).unwrap().params.insert("step".into(), n(1e-8));
    assert!(errors(&b.p).iter().all(|e| !e.contains("circuit time step")));
    b.p.comp_mut(st).unwrap().params.insert("step".into(), n(0.0));
    assert!(errors(&b.p).iter().all(|e| !e.contains("circuit time step")));
}
