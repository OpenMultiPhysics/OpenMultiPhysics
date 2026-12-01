//! General model-check rules: messages that name the parts involved and say how to fix them.

mod common;
use common::*;
use omp::model::{Connection, InterfaceRef};
use omp::validate::validate;

fn texts(p: &Project) -> Vec<String> {
    validate(p).iter().map(|i| format!("{}{}", if i.error { "ERROR " } else { "warning " }, i.text(p))).collect()
}

#[test]
fn unknown_attribute_keys_are_reported_with_a_suggestion() {
    let mut b = B::new("x", "");
    let body = b.add("body", "Mass1", 0.0, 0.0, &[]);
    b.p.comp_mut(body).unwrap().params.insert("masss".into(), Value::Num(3.0));
    b.p.comp_mut(body).unwrap().params.insert("bogus_key".into(), Value::Num(1.0));
    let t = texts(&b.p);
    assert!(t.iter().any(|m| m.starts_with("warning Mass1: unknown attribute 'masss'") && m.contains("did you mean 'mass'")), "{t:?}");
    assert!(t.iter().any(|m| m.contains("unknown attribute 'bogus_key'") && m.contains("ignored")), "{t:?}");
    // a model with only library attributes has none
    let ok = demo_id("pendulum");
    assert!(!texts(&ok).iter().any(|m| m.contains("unknown attribute")), "{:?}", texts(&ok));
}

#[test]
fn connection_issues_name_both_ends() {
    let mut p = Project::default();
    let sh = p.add("shaft", [0.0, 0.0]);
    let body = p.add("body", [100.0, 0.0]);
    p.rename(sh, "Flywheel");
    p.rename(body, "Arm");
    // such a connection cannot be made in the app; a hand-edited file can contain it
    p.connections.push(Connection { a: InterfaceRef { comp: sh, interface: "shaft".into() }, b: InterfaceRef { comp: body, interface: "frame".into() }, pts: vec![], ends: None, auto_sides: false });
    let t = texts(&p);
    let m = t.iter().find(|m| m.contains("joins a")).unwrap_or_else(|| panic!("{t:?}"));
    assert!(m.contains("Flywheel.shaft — Arm.frame") && m.contains("shaft_body"), "{m}");
    p.connections[0].b.interface = "nope".into();
    let t = texts(&p);
    assert!(t.iter().any(|m| m.contains("Flywheel.shaft — Arm.nope") && m.contains("does not exist")), "{t:?}");
}

#[test]
fn hints_say_how_to_fix() {
    let p = Project::default();
    assert!(texts(&p).iter().any(|m| m.contains("model is empty") && m.contains("add components")));
    let mut p = Project::default();
    let pr = p.add("point_probe", [0.0, 0.0]);
    p.rename(pr, "Probe");
    assert!(texts(&p).iter().any(|m| m.starts_with("ERROR Probe: is not connected") && m.contains("'at'")), "{:?}", texts(&p));
}

#[test]
fn a_circuit_does_not_hide_the_missing_harmonic_load_of_a_mechanical_model() {
    // steady-state study of a mass with a circuit next to it, but no harmonic load: the mechanics respond with zero
    let mut b = B::new("x", "");
    b.add("body", "M", 0.0, 0.0, &[]);
    b.add("el_ground", "G", 100.0, 0.0, &[]);
    b.p.study.kind = StudyKind::Frequency;
    assert!(texts(&b.p).iter().any(|m| m.contains("without a harmonic load")), "{:?}", texts(&b.p));
    // a circuit alone has its own AC sweep: no such warning
    let mut b = B::new("x", "");
    b.add("el_ground", "G", 100.0, 0.0, &[]);
    b.p.study.kind = StudyKind::Frequency;
    assert!(!texts(&b.p).iter().any(|m| m.contains("without a harmonic load")), "{:?}", texts(&b.p));
}
