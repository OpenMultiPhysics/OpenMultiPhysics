//! Saved models that store earlier labels of dropdown choices (and the removed `lattice` attribute of
//! `cfd_domain`) open with the current ones, for every model format.
//!
//! Choices: `hybrid` of `fvm_flow_2d` (both earlier labels), `bubble` of `fvm_twofluid_2d`, `material` of
//! `mag_core` (four presets). Expected after `migrate` of a project saved in format 3 (the format that skipped the
//! per-component upgrades) and of one in the current format:
//! * the component values hold the current labels, the log reports the change, a second `migrate` changes nothing;
//! * a choice case parameter is renamed (options and values) only for the attributes it drives: the one bound to
//!   `mag_core.material` follows, the one with the same label bound to another attribute is left alone, and a
//!   duplicate that the renaming makes in the options is removed;
//! * a subassembly definition (its component and the default of the exposed parameter) and the value an instance
//!   stores for that parameter follow;
//! * `cfd_domain` with `lattice = D3Q27` gets `dim = 3D (D3Q27)` and loses `lattice`; `D3Q19` or a 2D `dim` is kept.

use omp::model::{ChoiceCaseParam, Project, Value};
use omp::subassembly::{SubDef, SubParam, SubTarget, add_instance};

fn choice(p: &Project, id: u32, key: &str) -> String {
    match p.comp(id).and_then(|c| c.params.get(key)) {
        Some(Value::Choice(v)) => v.clone(),
        other => panic!("attribute {key}: {other:?}"),
    }
}

fn model(format: u32) -> (Project, [u32; 8]) {
    let mut p = Project::default();
    let a = p.add("fvm_flow_2d", [0.0, 0.0]);
    let b = p.add("fvm_flow_2d", [100.0, 0.0]);
    let c = p.add("fvm_twofluid_2d", [200.0, 0.0]);
    let d = p.add("mag_core", [300.0, 0.0]);
    let e = p.add("mag_core", [400.0, 0.0]);
    let f = p.add("cfd_domain", [500.0, 0.0]);
    let g = p.add("cfd_domain", [600.0, 0.0]);
    p.set(a, "hybrid", Value::Choice("SBES (DDES shielding)".into()));
    p.set(b, "hybrid", Value::Choice("SBES (hybrid RANS-LES)".into()));
    p.set(c, "bubble", Value::Choice("From the subcooling (Fluent 14-527)".into()));
    p.set(d, "material", Value::Param("core".into()));
    // a dropdown that is not renamed, bound to a case parameter with the same label among its options
    p.set(e, "loss_model", Value::Param("other".into()));
    p.set(f, "lattice", Value::Choice("D3Q27".into()));
    p.set(g, "lattice", Value::Choice("D3Q27".into()));
    p.set(g, "dim", Value::Choice("2D (D2Q9)".into()));
    let cp = |name: &str, options: &[&str], values: &[&str]| ChoiceCaseParam {
        name: name.into(),
        description: String::new(),
        options: options.iter().map(|s| s.to_string()).collect(),
        values: values.iter().map(|s| s.to_string()).collect(),
    };
    p.cases.choice_params.push(cp(
        "core",
        &["Silicon steel M19", "Ferrite N87", "MnZn power ferrite", "Permendur 49", "Custom"],
        &["Ferrite N87", "Permendur 49"],
    ));
    p.cases.choice_params.push(cp("other", &["Ferrite N87", "None"], &["Ferrite N87"]));

    // a definition with a core whose material is an exposed parameter, and an instance that stores a value
    let mut scratch = Project::default();
    let inner = scratch.add("mag_core", [0.0, 0.0]);
    let mut core = scratch.comp(inner).unwrap().clone();
    core.params.insert("material".into(), Value::Choice("M270-35A".into()));
    p.subs.push(SubDef {
        name: "core_def".into(),
        description: String::new(),
        components: vec![core],
        connections: vec![],
        notes: vec![],
        next_id: inner + 1,
        ports: vec![],
        params: vec![SubParam {
            name: "mat".into(),
            label: String::new(),
            help: String::new(),
            default: Value::Choice("Ferrite N87".into()),
            targets: vec![SubTarget { comp: inner, key: "material".into() }],
        }],
        default_fidelity: String::new(),
        variants: Default::default(),
    });
    let inst = add_instance(&mut p, "core_def", [700.0, 0.0], None).unwrap();
    p.set(inst, "mat", Value::Choice("Permendur 49".into()));
    p.format = format;
    (p, [a, b, c, d, e, f, g, inst])
}

fn check(format: u32) {
    let (mut p, [a, b, c, d, e, f, g, inst]) = model(format);
    let log = omp::migrate::migrate(&mut p);
    assert!(log.iter().any(|l| l.contains("choice value(s) renamed")), "format {format}: {log:?}");
    assert!(log.iter().any(|l| l.contains("'lattice'")), "format {format}: {log:?}");
    assert_eq!(choice(&p, a, "hybrid"), "DDES shielding");
    assert_eq!(choice(&p, b, "hybrid"), "DDES shielding");
    assert_eq!(choice(&p, c, "bubble"), "From the subcooling (Kurul-Podowski)");
    let strs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let core = &p.cases.choice_params[0];
    assert_eq!(
        core.options,
        strs(&["Non-oriented electrical steel (M19-class)", "MnZn power ferrite", "Fe-49Co-2V alloy", "Custom"]),
        "renamed, without the duplicate"
    );
    assert_eq!(core.values, strs(&["MnZn power ferrite", "Fe-49Co-2V alloy"]));
    let other = &p.cases.choice_params[1];
    assert_eq!(other.options, strs(&["Ferrite N87", "None"]), "a case parameter of another attribute is not renamed");
    assert_eq!(other.values, strs(&["Ferrite N87"]));
    let def = &p.subs[0];
    assert_eq!(choice_of(&def.components[0], "material"), "Non-oriented electrical steel (0.35 mm)");
    assert_eq!(def.params[0].default, Value::Choice("MnZn power ferrite".into()));
    assert_eq!(choice(&p, inst, "mat"), "Fe-49Co-2V alloy");
    assert!(matches!(p.comp(d).unwrap().params.get("material"), Some(Value::Param(n)) if n == "core"));
    assert!(matches!(p.comp(e).unwrap().params.get("loss_model"), Some(Value::Param(n)) if n == "other"));
    assert_eq!(choice(&p, f, "dim"), "3D (D3Q27)");
    assert!(!p.comp(f).unwrap().params.contains_key("lattice") && !p.comp(g).unwrap().params.contains_key("lattice"));
    assert_eq!(choice(&p, g, "dim"), "2D (D2Q9)");

    let again = omp::migrate::migrate(&mut p);
    assert!(!again.iter().any(|l| l.contains("renamed") || l.contains("'lattice'")), "format {format}: {again:?}");
}

fn choice_of(c: &omp::model::Component, key: &str) -> String {
    match c.params.get(key) {
        Some(Value::Choice(v)) => v.clone(),
        other => panic!("attribute {key}: {other:?}"),
    }
}

#[test]
fn fvm_choice_label_migration() {
    check(3);
    check(omp::model::FORMAT);
}

/// A `mag_core` that stores an earlier preset directly (no case parameter) follows too.
#[test]
fn fvm_choice_label_migration_direct_values() {
    let mut p = Project::default();
    let ids: Vec<u32> = (0..4).map(|i| p.add("mag_core", [100.0 * i as f32, 0.0])).collect();
    let old = ["Silicon steel M19", "M270-35A", "Ferrite N87", "Permendur 49"];
    let new = [
        "Non-oriented electrical steel (M19-class)",
        "Non-oriented electrical steel (0.35 mm)",
        "MnZn power ferrite",
        "Fe-49Co-2V alloy",
    ];
    for (id, o) in ids.iter().zip(old) {
        p.set(*id, "material", Value::Choice(o.into()));
    }
    omp::migrate::migrate(&mut p);
    for (id, n) in ids.iter().zip(new) {
        assert_eq!(choice(&p, *id, "material"), n);
    }
}
