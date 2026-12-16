//! A domain that a study does not solve must be reported by the model check, otherwise the run completes with a
//! single-physics answer that looks like a coupled one. Each model below puts a heat network, a liquid network, a
//! refrigerant loop or a gas network in a study kind that leaves it out or restricts it; the check must say so, as an
//! error or a warning as stated, with a fragment that names the studies that work. A control model in the supported
//! study must not carry the message. Structural check of `omp::validate::validate`, no numerical reference. The
//! fragments are the messages of `thermal_net.rs`, `hyd/mod.rs`, `refrig/mod.rs` and `gas/link.rs`.

use crate::common::*;
use omp::demos::fc;
use omp::validate::validate;

fn listing(p: &Project) -> Vec<String> {
    validate(p).iter().map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg)).collect()
}

/// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
fn expect(what: &str, p: &Project, error: bool, needle: &str) {
    let issues = validate(p);
    assert!(
        issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
        "{what}: expected {} containing '{needle}', got {:#?}",
        if error { "an error" } else { "a warning" },
        listing(p)
    );
}

/// Fails when any issue of the check of `p` contains `needle` (control model in the supported study).
fn expect_absent(what: &str, p: &Project, needle: &str) {
    let issues = validate(p);
    assert!(!issues.iter().any(|i| i.msg.contains(needle)), "{what}: unexpected '{needle}' in {:#?}", listing(p));
}

/// Fixed temperature -- conduction -- connection area of a thermal FE part, in the given study.
fn thermal_network_on_fe_part(study: StudyKind) -> Project {
    let mut b = B::new("heat network on an FE part", "");
    let fe = b.add("fe_solid", "Die", 0.0, 0.0, &[("physics", ch("Thermal (multiphysics)"))]);
    let path = b.add("th_conduction", "Path", 200.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(1.0))]);
    let sink = b.add("th_temperature", "Sink", 400.0, 0.0, &[("T", fc(300.0))]);
    b.con(fe, "top", path, "a");
    b.con(path, "b", sink, "node");
    b.p.study.kind = study;
    b.p
}

/// A thermal mass held by a fixed temperature (a complete lumped network), optionally next to a rigid body.
fn lumped_network(study: StudyKind, with_body: bool) -> Project {
    let mut b = B::new("lumped network", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[]);
    let s = b.add("th_temperature", "Sink", 200.0, 0.0, &[("T", fc(300.0))]);
    b.con(m, "node", s, "node");
    if with_body {
        b.add("body", "Body", 0.0, 200.0, &[("mass_mode", ch("Point mass"))]);
    }
    b.p.study.kind = study;
    b.p
}

/// Flow source -> pipe -> reservoir (liquid network) in the given study.
fn liquid_line(study: StudyKind) -> Project {
    let mut b = B::new("liquid line", "");
    let src = b.add("hyd_ambient", "Source", 0.0, 0.0, &[("mode", ch("Flow source"))]);
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[]);
    let out = b.add("hyd_ambient", "Outlet", 400.0, 0.0, &[]);
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", out, "node");
    b.p.study.kind = study;
    b.p
}

/// Closed refrigerant loop: compressor -> condenser -> expansion valve -> evaporator -> compressor.
fn refrigerant_loop(study: StudyKind) -> Project {
    let mut b = B::new("refrigerant loop", "");
    let comp = b.add("ref_compressor", "Comp", 0.0, 0.0, &[]);
    let cond = b.add("ref_condenser", "Cond", 200.0, 0.0, &[]);
    let valve = b.add("ref_valve", "Valve", 400.0, 0.0, &[]);
    let evap = b.add("ref_evaporator", "Evap", 600.0, 0.0, &[]);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.p.study.kind = study;
    b.p
}

/// A gas pipe (and optionally an Acoustic Source) in the given study.
fn gas_network(study: StudyKind, with_source: bool) -> Project {
    let mut b = B::new("gas network", "");
    b.add("gas_pipe", "Pipe", 0.0, 0.0, &[]);
    if with_source {
        b.add("gas_source", "Source", 200.0, 0.0, &[]);
    }
    b.p.study.kind = study;
    b.p
}

#[test]
fn heat_network_coupled_to_fe_parts_needs_a_transient_study() {
    let msg = "the thermal network is coupled to FE parts in the Transient study only";
    for study in [StudyKind::Static, StudyKind::Modal] {
        expect(
            &format!("heat network on an FE part, {} study", study.name()),
            &thermal_network_on_fe_part(study),
            true,
            msg,
        );
    }
    expect_absent(
        "heat network on an FE part, Transient study",
        &thermal_network_on_fe_part(StudyKind::Transient),
        msg,
    );
}

#[test]
fn heat_components_in_modal_and_frequency_studies() {
    // a heat network alone has nothing to solve in a modal or frequency-domain study: error naming the studies that work
    for study in [StudyKind::Modal, StudyKind::Frequency] {
        expect(
            &format!("heat network alone, {} study", study.name()),
            &lumped_network(study, false),
            true,
            "a heat transfer network alone needs a Transient or Static study",
        );
    }
    for study in [StudyKind::Transient, StudyKind::Static] {
        expect_absent(
            &format!("heat network alone, {} study", study.name()),
            &lumped_network(study, false),
            "a heat transfer network alone needs",
        );
    }
    // next to another physics the network is left out of the study and the rest runs: warning, not an error
    for study in [StudyKind::Modal, StudyKind::Frequency] {
        let p = lumped_network(study, true);
        expect(
            &format!("heat network next to a body, {} study", study.name()),
            &p,
            false,
            "heat transfer components take no part in modal and frequency-domain studies",
        );
        expect_absent(
            &format!("heat network next to a body, {} study", study.name()),
            &p,
            "a heat transfer network alone needs",
        );
    }
}

#[test]
fn liquid_network_runs_in_transient_and_static_studies_only() {
    let msg = "liquid hydraulic networks run in the Transient and Static studies";
    for study in [StudyKind::Modal, StudyKind::Frequency] {
        expect(&format!("liquid line, {} study", study.name()), &liquid_line(study), true, msg);
    }
    for study in [StudyKind::Transient, StudyKind::Static] {
        expect_absent(&format!("liquid line, {} study", study.name()), &liquid_line(study), msg);
    }
}

#[test]
fn refrigerant_loop_runs_in_transient_and_static_studies_only() {
    let msg = "refrigerant cycles run in the Transient and Static studies";
    for study in [StudyKind::Modal, StudyKind::Frequency] {
        expect(&format!("refrigerant loop, {} study", study.name()), &refrigerant_loop(study), true, msg);
    }
    for study in [StudyKind::Transient, StudyKind::Static] {
        expect_absent(&format!("refrigerant loop, {} study", study.name()), &refrigerant_loop(study), msg);
    }
}

#[test]
fn gas_network_study_limits() {
    let msg = "gas dynamics components take part in Transient and Steady State (acoustic) studies only";
    for study in [StudyKind::Static, StudyKind::Modal] {
        expect(&format!("gas network, {} study", study.name()), &gas_network(study, false), false, msg);
    }
    expect_absent("gas network, Transient study", &gas_network(StudyKind::Transient, false), msg);
    // the frequency-domain gas analysis is driven by an Acoustic Source
    expect(
        "gas network without source, Frequency study",
        &gas_network(StudyKind::Frequency, false),
        false,
        "the frequency-domain gas acoustics needs an Acoustic Source",
    );
    expect_absent(
        "gas network with source, Frequency study",
        &gas_network(StudyKind::Frequency, true),
        "gas acoustics needs an Acoustic Source",
    );
}

#[test]
fn heated_group_without_sink_in_static_and_transient_studies() {
    // heat source -> conduction -> heat source: heat enters, nothing stores it and nothing removes it
    let group = |study: StudyKind| {
        let mut b = B::new("heated group", "");
        let q1 = b.add("th_heat_source", "Q1", 0.0, 0.0, &[("P", fc(10.0))]);
        let path = b.add("th_conduction", "Path", 200.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(1.0))]);
        let q2 = b.add("th_heat_source", "Q2", 400.0, 0.0, &[("P", fc(0.0))]);
        b.con(q1, "node", path, "a");
        b.con(path, "b", q2, "node");
        b.p.study.kind = study;
        b.p
    };
    expect(
        "heated group, Static study",
        &group(StudyKind::Static),
        true,
        "Static study: this heated group of thermal nodes has no heat sink",
    );
    expect(
        "heated group, Transient study",
        &group(StudyKind::Transient),
        false,
        "has neither a heat sink nor any heat capacity",
    );
    // a Thermal Mass gives the group a heat capacity: the Transient warning goes away
    let mut b = B::new("heated mass", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", fc(10.0))]);
    let m = b.add("th_mass", "Mass", 200.0, 0.0, &[]);
    b.con(q, "node", m, "node");
    b.p.study.kind = StudyKind::Transient;
    expect_absent("heated mass, Transient study", &b.p, "has neither a heat sink nor any heat capacity");
}
