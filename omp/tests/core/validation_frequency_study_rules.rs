//! The frequency-domain study linearizes the model about its initial state and drives it with harmonic loads. The model
//! check must say when it has no harmonic input (the response is zero), when the sweep range or the number of points
//! is wrong or too coarse, and which components the linearization leaves out (imposed motions, contact, peridynamic
//! matter, vehicles), and the Modal and Frequency studies must report that they do not solve an electrostatic field.
//! Each bad model must produce an issue (error or warning, as stated) containing the quoted fragment; a model with a
//! harmonic load must not carry the zero-response warning. Structural check of `omp::validate::validate`, no
//! numerical reference. The fragments are the messages of `validate.rs`.

use crate::common::*;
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

/// Fails when any issue of the check of `p` contains `needle`.
fn expect_absent(what: &str, p: &Project, needle: &str) {
    assert!(!validate(p).iter().any(|i| i.msg.contains(needle)), "{what}: unexpected '{needle}' in {:#?}", listing(p));
}

/// A point mass in a Frequency study with the sweep `f_min` .. `f_max` Hz in `n_freq` points, plus the given components.
fn sweep(f_min: f64, f_max: f64, n_freq: usize, extra: &[&str]) -> Project {
    let mut b = B::new("frequency study", "");
    b.add("body", "Body", 0.0, 0.0, &[("mass_mode", ch("Point mass"))]);
    for (k, kind) in extra.iter().enumerate() {
        b.add(kind, &format!("Extra{k}"), 200.0 * (k + 1) as f32, 0.0, &[]);
    }
    b.p.study.kind = StudyKind::Frequency;
    b.p.study.f_min = f_min;
    b.p.study.f_max = f_max;
    b.p.study.n_freq = n_freq;
    b.p
}

#[test]
fn frequency_sweep_without_input_range_or_resolution() {
    expect(
        "no harmonic load",
        &sweep(1.0, 100.0, 100, &[]),
        false,
        "frequency-domain study without a harmonic load (Force / Moment, Pressure, Torque Source, Applied Torque): the response is zero",
    );
    // a Force component is a harmonic load: the zero-response warning goes away
    expect_absent("sweep with a Force", &sweep(1.0, 100.0, 100, &["force"]), "the response is zero");
    expect(
        "f_min = 0",
        &sweep(0.0, 100.0, 100, &[]),
        true,
        "frequency-domain study: the frequency range must satisfy 0 < f_min ≤ f_max: set a positive start frequency f_min with f_min ≤ f_max in Run Setup",
    );
    expect(
        "f_max below f_min",
        &sweep(10.0, 5.0, 100, &[]),
        true,
        "frequency-domain study: the frequency range must satisfy 0 < f_min ≤ f_max: set a positive start frequency f_min with f_min ≤ f_max in Run Setup",
    );
    expect(
        "no frequency points",
        &sweep(1.0, 100.0, 0, &[]),
        true,
        "frequency-domain study: number of frequency points must be ≥ 1: set 'Number of frequencies' to at least 1 in Run Setup",
    );
    expect(
        "three frequency points",
        &sweep(1.0, 100.0, 3, &[]),
        false,
        "frequency sweep has only 3 points across 1–100 Hz, which may miss narrow resonance peaks; increase 'Number of frequencies'",
    );
    expect(
        "equal limits",
        &sweep(10.0, 10.0, 5, &[]),
        false,
        "f_min equals f_max (10 Hz) with 5 frequency points (all points evaluate the same frequency): set f_max > f_min for a sweep, or set 'Number of frequencies' to 1",
    );
    // a resolved sweep is clean of the range and resolution messages
    let ok = sweep(1.0, 100.0, 100, &["force"]);
    expect_absent("resolved sweep", &ok, "frequency sweep has only");
    expect_absent("resolved sweep", &ok, "the frequency range must satisfy");
}

#[test]
fn linearization_leaves_components_out() {
    for (kind, needle) in [
        (
            "prescribed_motion",
            "imposed motions are held at their initial state in the frequency-domain study (they are constraints, not harmonic inputs): use a harmonic Force / Moment or Torque Source",
        ),
        ("floor", "contact is not part of the linearized frequency-domain model: switch to a Transient study"),
        (
            "peri_solid",
            "peridynamic matter is not linearized in the frequency-domain study: switch to a Transient or Static study",
        ),
        (
            "vehicle_wheeled",
            "vehicles (tires, terrain contact, drivers) are not linearized in the frequency-domain study: switch to a Transient study",
        ),
    ] {
        expect(&format!("{kind} in a Frequency study"), &sweep(1.0, 100.0, 100, &[kind]), false, needle);
    }
    // the same components in a Transient study carry none of these messages
    let mut p = sweep(1.0, 100.0, 100, &["prescribed_motion", "floor"]);
    p.study.kind = StudyKind::Transient;
    expect_absent("Transient study with a floor", &p, "not part of the linearized frequency-domain model");
    expect_absent(
        "Transient study with a prescribed motion",
        &p,
        "held at their initial state in the frequency-domain study",
    );
}

#[test]
fn electrostatic_part_in_modal_and_frequency_studies() {
    let part = |study: StudyKind| {
        let mut b = B::new("electrostatics part", "");
        b.add("fe_solid", "Dielectric", 0.0, 0.0, &[("physics", ch("Scalar field: electrostatics (Tetra 4_P)"))]);
        b.p.study.kind = study;
        b.p
    };
    for study in [StudyKind::Modal, StudyKind::Frequency] {
        expect(
            &format!("electrostatics part, {} study", study.name()),
            &part(study),
            false,
            "does not solve the electrostatic field: use a Static or Transient study",
        );
    }
    expect_absent(
        "electrostatics part, Static study",
        &part(StudyKind::Static),
        "does not solve the electrostatic field",
    );
    // every electrostatics part needs an electrode, in any study
    expect(
        "electrostatics part without an electrode",
        &part(StudyKind::Static),
        true,
        "an electrostatics part needs at least one Electrode (Electric Potential) on a connection area",
    );
}
