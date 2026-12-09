//! `PropLaw::UserCode` (a material property computed by the `omp_property` entry of a user-code module) inside a
//! `MaterialDef`: evaluation, the generic property resolution, the component attributes and the model check.
//!
//! The module is the Arrhenius law of `builtin:physics`, A exp(-Ea/R / T) with A = 2.5e3, Ea/R = 8000 K, so the law must
//! equal `PropLaw::Arrhenius` to 1e-12 relative. As the thermal conductivity of a material it must reach the `k` attribute of
//! a `th_conduction` component; a conductivity module that is missing or lacks `omp_property` is reported by
//! `MaterialDef::user_code_problems` (one message per property, naming the material and the property).
//!
//! A custom module is written inline as WAT: `omp_property` returns 100 + T/10 (a linear law) and the test checks the value at
//! 300 K (130) and the JSON round trip of the law.

use omp::materials::{MaterialState, PropLaw, apply_material_to_component_params, find_builtin_material};
use omp::model::Value;
use std::collections::BTreeMap;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

const LINEAR: &str = r#"(module
  (memory (export "memory") 1)
  (func (export "omp_abi_version") (result i32) (i32.const 1))
  (func (export "omp_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "omp_property") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (f64.store (local.get $out)
      (f64.add (f64.const 100) (f64.mul (f64.const 0.1) (f64.load (local.get $in)))))
    (i32.const 0)))"#;

#[test]
fn user_code_law_equals_arrhenius_and_feeds_component_attributes() {
    let law = PropLaw::UserCode { module: "builtin:physics".into(), params: vec![2.5e3, 8000.0] };
    let reference = PropLaw::Arrhenius { pre: 2.5e3, ea_over_r: 8000.0 };
    for t in [250.0, 293.15, 500.0, 900.0] {
        let st = MaterialState::at_temp_k(t);
        assert!(rel(law.eval(&st, &[]), reference.eval(&st, &[])) < 1e-12, "T = {t} K");
    }
    assert_eq!(law.kind_label(), "User code");

    let mut mat = find_builtin_material("steel_s355").unwrap();
    mat.k_th = PropLaw::UserCode { module: LINEAR.into(), params: vec![] };
    assert!(mat.user_code_problems().is_empty());
    let mut p = BTreeMap::new();
    apply_material_to_component_params(&mat, &MaterialState::at_temp_k(300.0), &[], "th_conduction", &mut p);
    match p.get("k") {
        Some(Value::Num(k)) => assert!((k - 130.0).abs() < 1e-9, "k = {k}"),
        other => panic!("k: {other:?}"),
    }

    let json = serde_json::to_string(&mat).unwrap();
    let back: omp::materials::MaterialDef = serde_json::from_str(&json).unwrap();
    assert_eq!(mat, back);
}

#[test]
fn faulty_user_code_laws_are_reported_per_property() {
    let mut mat = find_builtin_material("steel_s355").unwrap();
    mat.k_th = PropLaw::UserCode { module: "builtin:pi".into(), params: vec![1.0, 0.0, -1.0, 1.0] }; // exports no omp_property
    mat.cp = PropLaw::UserCode { module: "missing_module.wasm".into(), params: vec![] };
    let issues = mat.user_code_problems();
    assert_eq!(issues.len(), 2, "{issues:?}");
    assert!(issues.iter().any(|m| m.contains("conductivity") && m.contains("omp_property")), "{issues:?}");
    assert!(issues.iter().any(|m| m.contains("specific heat") && m.contains("not found")), "{issues:?}");
    // evaluation never panics: a failing law is NaN
    assert!(mat.k_th.eval(&MaterialState::default(), &[]).is_nan());
}
