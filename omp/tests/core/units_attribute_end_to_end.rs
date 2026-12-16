//! Attribute values given with units reach the solver as the same SI numbers.
//!
//! An attribute can be typed with a unit in two places: as a text with a unit suffix in the
//! assistant tools (`set_params` with "1 kΩ", "2 kN/m", "500 mm"), and as a unit-annotated
//! expression in the model (`Value::Param("1[kΩ]")`, evaluated in SI and converted to the unit of the
//! attribute). A conversion slip is a result that is wrong by a power of ten with nothing to flag it.
//! Reference: the same model written in SI. The two runs are the same computation on the same
//! numbers, so the channels must agree to round-off; the tolerance is 1e-12 of the channel range
//! (the conversion factors 1e-3, 1e-6 and 1e3 are not exact in binary, so a last-digit difference
//! of the inputs is allowed, nothing more). Independent of that comparison, the SI run is checked
//! against the closed form so that "equal" cannot mean "equally wrong":
//!   * RC step (el_rc_step: V = 5 V pulse, R = 1 kΩ, C = 1 µF, tau = 1 ms): v_C(5 ms) =
//!     5 (1 - e^-5) = 4.96631 V within 1e-3 V (output step 50 µs, implicit integration);
//!   * spring-mass (spring_mass_cases case 0: m = 10 kg, k = 2000 N/m, c = 20 N s/m): damped period
//!     T_d = 2π / sqrt(k/m - (c/2m)^2) = 0.445403 s from the zero crossings about the static
//!     equilibrium, within 0.5 % (dt = 1 ms, implicit integration).
//! A unit of the wrong family ("1 kg" for a resistance) must be refused.

use crate::common::*;
use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value as Json, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let d = std::env::temp_dir().join(format!("omp_units_{}_{}", tag, std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn call(l: &Local, tool: &str, args: Json) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn one_param(comp: &str, key: &str, text: &str) -> Json {
    let mut params = serde_json::Map::new();
    params.insert(key.to_string(), Json::String(text.to_string()));
    json!({"component": comp, "params": params})
}

fn ok(l: &Local, tool: &str, args: Json) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

/// Applies `edits` (component, attribute, text with unit) through the assistant tools to a model
/// file and returns the project that comes back from the saved file.
fn edit_with_tools(p: &Project, dir: &Dir, edits: &[(&str, &str, &str)]) -> Project {
    let (src, dst) = (dir.file("in.json"), dir.file("out.json"));
    omp::run::save_file(&src, p, None).unwrap();
    let l = Local::new();
    ok(&l, "open_model", json!({"path": src.display().to_string()}));
    for (comp, key, text) in edits {
        ok(&l, "set_params", one_param(comp, key, text));
    }
    ok(&l, "save_model", json!({"path": dst.display().to_string()}));
    omp::run::load_file(&dst).unwrap().0
}

fn num_attr(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).and_then(|c| c.params.get(key)) {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} is {other:?}, expected a plain number"),
    }
}

/// Largest difference between two channels relative to the range of the reference.
fn max_dev(a: &CaseResult, b: &CaseResult, comp: &str, name: &str) -> f64 {
    let (x, y) = (channel(a, comp, name), channel(b, comp, name));
    assert_eq!(x.len(), y.len(), "{comp}:{name} sample counts differ: {} vs {}", x.len(), y.len());
    let range = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - x.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(range > 0.0, "{comp}:{name} is constant; the comparison would prove nothing");
    x.iter().zip(&y).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / range
}

fn with_params(mut p: Project, set: &[(&str, &str, Value)]) -> Project {
    for (comp, key, v) in set {
        let id = p.components.iter().find(|c| c.name == *comp).unwrap_or_else(|| panic!("no component {comp}")).id;
        p.comp_mut(id).unwrap().params.insert((*key).into(), v.clone());
    }
    p
}

const RC_TOL: f64 = 1e-3;

fn check_rc_closed_form(r: &CaseResult) {
    let v_end = last(r, "C1", "voltage");
    let t_end = *r.time.last().unwrap();
    let want = 5.0 * (1.0 - (-t_end / 1e-3).exp());
    close(v_end, want, RC_TOL, "v_C at the end of the RC step");
}

#[test]
fn rc_step_with_unit_suffixed_values_equals_si() {
    let si = demo_id("el_rc_step");
    let r_si = run(&si, 0);
    check_rc_closed_form(&r_si);

    // 1. text with unit suffix through the assistant tools
    let dir = Dir::new("rc");
    let q = edit_with_tools(&si, &dir, &[("R1", "r", "1 kΩ"), ("C1", "c", "1 µF")]);
    assert_rel_close(num_attr(&q, "R1", "r"), 1000.0, 1e-12, "R1.r from '1 kΩ'");
    assert_rel_close(num_attr(&q, "C1", "c"), 1e-6, 1e-12, "C1.c from '1 µF'");
    let dev = max_dev(&r_si, &run(&q, 0), "C1", "voltage");
    assert!(dev <= 1e-12, "tool route: v_C deviates from the SI run by {dev:.3e} of its range (limit 1e-12)");

    // other spellings of the same values: milli-ohm scale and a different prefix on the capacitor
    let q2 = edit_with_tools(&si, &dir, &[("R1", "r", "1000000 mΩ"), ("C1", "c", "1000 nF")]);
    assert_rel_close(num_attr(&q2, "R1", "r"), 1000.0, 1e-12, "R1.r from '1000000 mΩ'");
    assert_rel_close(num_attr(&q2, "C1", "c"), 1e-6, 1e-12, "C1.c from '1000 nF'");

    // 2. unit-annotated expressions stored in the model
    let e = with_params(
        si.clone(),
        &[("R1", "r", Value::Param("1[kΩ]".into())), ("C1", "c", Value::Param("1000[nF]".into()))],
    );
    let r_e = run(&e, 0);
    let dev = max_dev(&r_si, &r_e, "C1", "voltage");
    assert!(dev <= 1e-12, "expression route: v_C deviates from the SI run by {dev:.3e} of its range (limit 1e-12)");
}

#[test]
fn spring_mass_with_unit_suffixed_values_equals_si() {
    let si = demo_id("spring_mass_cases");
    let r_si = run(&si, 0);
    // closed form: damped period about the static equilibrium z_eq = -l0 - m g / k
    let (m, k, c, l0) = (10.0_f64, 2000.0_f64, 20.0_f64, 0.5_f64);
    let g = si.study.gravity[2].abs();
    let z = channel(&r_si, "Mass", "position z");
    let z_eq = -l0 - m * g / k;
    let cross: Vec<f64> = r_si
        .time
        .windows(2)
        .zip(z.windows(2))
        .filter(|(t, w)| t[0] > 0.6 && (w[0] - z_eq) * (w[1] - z_eq) < 0.0)
        .map(|(t, w)| t[0] + (t[1] - t[0]) * (z_eq - w[0]) / (w[1] - w[0]))
        .collect();
    assert!(cross.len() >= 3, "too few equilibrium crossings: {}", cross.len());
    let per = 2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64;
    let t_d = std::f64::consts::TAU / (k / m - (c / (2.0 * m)).powi(2)).sqrt();
    assert!(rel(per, t_d) < 5e-3, "SI run: damped period {per:.6} s, closed form {t_d:.6} s");

    // 1. through the assistant tools: mass in g, stiffness in kN/m, damping in kN s/m, length in mm
    let dir = Dir::new("sm");
    let q = edit_with_tools(
        &si,
        &dir,
        &[
            ("Mass", "mass", "10000 g"),
            ("Suspension", "k", "2 kN/m"),
            ("Suspension", "c", "0.02 kN·s/m"),
            ("Suspension", "l0", "500 mm"),
        ],
    );
    assert_rel_close(num_attr(&q, "Mass", "mass"), 10.0, 1e-12, "mass from '10000 g'");
    assert_rel_close(num_attr(&q, "Suspension", "k"), 2000.0, 1e-12, "k from '2 kN/m'");
    assert_rel_close(num_attr(&q, "Suspension", "c"), 20.0, 1e-12, "c from '0.02 kN·s/m'");
    assert_rel_close(num_attr(&q, "Suspension", "l0"), 0.5, 1e-12, "l0 from '500 mm'");
    let dev = max_dev(&r_si, &run(&q, 0), "Mass", "position z");
    assert!(dev <= 1e-12, "tool route: z deviates from the SI run by {dev:.3e} of its range (limit 1e-12)");

    // 2. unit-annotated expressions stored in the model
    let e = with_params(
        si.clone(),
        &[
            ("Mass", "mass", Value::Param("10000[g]".into())),
            ("Suspension", "k", Value::Param("2[kN/m]".into())),
            ("Suspension", "c", Value::Param("20[N·s/m]".into())),
            ("Suspension", "l0", Value::Param("500[mm]".into())),
        ],
    );
    let dev = max_dev(&r_si, &run(&e, 0), "Mass", "position z");
    assert!(dev <= 1e-12, "expression route: z deviates from the SI run by {dev:.3e} of its range (limit 1e-12)");
}

#[test]
fn a_unit_of_the_wrong_family_is_refused() {
    let dir = Dir::new("bad");
    let p = demo_id("el_rc_step");
    let src = dir.file("in.json");
    omp::run::save_file(&src, &p, None).unwrap();
    let l = Local::new();
    ok(&l, "open_model", json!({"path": src.display().to_string()}));
    // a mass for a resistance, a length for a capacitance
    for (comp, key, text) in [("R1", "r", "1 kg"), ("C1", "c", "5 mm")] {
        let r = call(&l, "set_params", one_param(comp, key, text));
        match r {
            Err(e) => assert!(!e.is_empty(), "empty error for {comp}.{key} = {text:?}"),
            Ok(m) => panic!("{comp}.{key} = {text:?} was accepted: {m}"),
        }
    }
    // the model is untouched by the refused edits
    let dst = dir.file("out.json");
    ok(&l, "save_model", json!({"path": dst.display().to_string()}));
    let q = omp::run::load_file(&dst).unwrap().0;
    assert_rel_close(num_attr(&q, "R1", "r"), 1000.0, 1e-15, "R1.r after refused edit");
    assert_rel_close(num_attr(&q, "C1", "c"), 1e-6, 1e-15, "C1.c after refused edit");
}
