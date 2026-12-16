//! The model check of the valvetrain components must say what is missing in a cam, follower, rocker, spring, valve or
//! actuator chain, and how to complete it: a valve nothing drives, a valve nothing closes, a cam that drives
//! nothing, an unwired follower end, a spring wired to the wrong part, a closing cam wired straight to a valve, a
//! shaft drive without a shaft, a lift table that is too short, a lobe whose flank is longer than the space between
//! lobes, a polydyne nose curvature outside its monotone range, and non-positive masses and lever lengths. Each bad model
//! must produce an issue (error or warning, as stated) containing the quoted fragment; the complete chain cam, tappet,
//! valve and spring must produce none. Structural check of `omp::validate::validate`, no numerical reference. The
//! fragments are the messages of `valvetrain/link.rs`.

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

/// One valvetrain component of `kind` with the attributes, in the given study.
fn single(kind: &str, params: &[(&str, Value)], study: StudyKind) -> Project {
    let mut b = B::new("valvetrain part", "");
    b.add(kind, "Part", 0.0, 0.0, params);
    b.p.study.kind = study;
    b.p
}

const SHAFT_DRIVE: &str = "Shaft interface (Chrono shaft)";

#[test]
fn valvetrain_needs_a_transient_study() {
    expect(
        "valve in a Static study",
        &single("vt_valve", &[], StudyKind::Static),
        true,
        "valvetrains run in the Transient study",
    );
}

#[test]
fn valve_driver_and_closing_rules() {
    let valve = single("vt_valve", &[], StudyKind::Transient);
    expect(
        "valve with nothing wired",
        &valve,
        true,
        "nothing drives the valve: wire its 'in' interface to a chain from a cam",
    );
    expect(
        "valve with nothing wired",
        &valve,
        false,
        "the valve has no spring, closing arm or actuator: nothing closes it",
    );
    expect(
        "valve of zero mass",
        &single("vt_valve", &[("mass", n(0.0))], StudyKind::Transient),
        true,
        "the valve mass must be positive",
    );

    // 'spring' wired to a part that is not a Valve Spring
    let mut b = B::new("valve with a tappet on the spring interface", "");
    let valve = b.add("vt_valve", "Valve", 0.0, 0.0, &[]);
    let tappet = b.add("vt_tappet", "Tappet", 200.0, 0.0, &[]);
    b.con(valve, "spring", tappet, "out");
    b.p.study.kind = StudyKind::Transient;
    expect(
        "valve spring wired to a tappet",
        &b.p,
        true,
        "the 'spring' interface is wired to a part that is not a Valve Spring",
    );

    // a closing cam acts on the valve through a Desmodromic Closing Arm, not directly
    let mut b = B::new("cam wired to the closing interface", "");
    let cam = b.add("vt_cam", "Cam", 0.0, 0.0, &[]);
    let valve = b.add("vt_valve", "Valve", 200.0, 0.0, &[]);
    b.con(cam, "follower", valve, "close");
    b.p.study.kind = StudyKind::Transient;
    expect(
        "closing cam wired straight to the valve",
        &b.p,
        true,
        "the closing cam must act on the valve through a Desmodromic Closing Arm",
    );
}

#[test]
fn cam_rules() {
    let cam = |params: &[(&str, Value)]| single("vt_cam", params, StudyKind::Transient);
    expect(
        "cam with nothing on 'follower'",
        &cam(&[]),
        false,
        "the cam drives nothing: wire 'follower' to the 'in' interface of a tappet, rocker, pushrod or valve",
    );
    expect(
        "cam on a shaft drive without a shaft",
        &cam(&[("speed_drive", ch(SHAFT_DRIVE))]),
        true,
        "the shaft drive needs a shaft wired to the 'shaft' interface (or choose the speed function)",
    );
    expect(
        "cam with a non-positive ratio",
        &cam(&[("speed_drive", ch(SHAFT_DRIVE)), ("ratio", n(0.0))]),
        true,
        "the ratio of cam to shaft revolutions must be positive",
    );
    // the lift table needs points over the whole cam revolution
    let table = FnSpec::Table { pts: vec![[0.0, 0.0], [180.0, 1.0]] };
    expect(
        "cam with a two-point lift table",
        &cam(&[("profile", ch("Lift table / data file (spline)")), ("table", f(table))]),
        true,
        "the lift table needs at least 4 points over the cam angle 0",
    );
    // flanks of 250 deg cannot fit between two lobes of one revolution
    expect(
        "cam with flanks of 250 degrees",
        &cam(&[("dur_open", n(250.0)), ("dur_close", n(250.0))]),
        true,
        "a flank is longer than 180.0° (half the angle between lobes)",
    );
    expect(
        "polydyne cam with k = 20",
        &cam(&[("profile", ch("Polydyne (high speed)")), ("nose_k", n(20.0))]),
        true,
        "the polydyne nose curvature k must be between 2 and 8",
    );
}

#[test]
fn follower_spring_and_actuator_rules() {
    let part = |kind: &str, params: &[(&str, Value)]| single(kind, params, StudyKind::Transient);
    for kind in ["vt_tappet", "vt_pushrod", "vt_rocker", "vt_desmo", "vt_hydraulic"] {
        let p = part(kind, &[]);
        expect(
            &format!("{kind} with nothing wired"),
            &p,
            true,
            "the 'in' interface is not wired: connect it to the 'follower' of a cam or the 'out' of the part before it",
        );
        expect(
            &format!("{kind} with nothing wired"),
            &p,
            true,
            "the 'out' interface is not wired: connect it to the 'in' of the next part",
        );
    }
    expect("tappet of zero mass", &part("vt_tappet", &[("mass", n(0.0))]), true, "the mass must be positive");
    expect("rocker with a zero input arm", &part("vt_rocker", &[("l_in", n(0.0))]), true, "'l_in' must be positive");
    expect(
        "desmodromic arm with a zero output arm",
        &part("vt_desmo", &[("l_out", n(0.0))]),
        true,
        "'l_out' must be positive",
    );
    expect(
        "spring with nothing wired",
        &part("vt_spring", &[]),
        true,
        "the spring is not wired to a valve: connect 'valve' to the 'spring' interface of a Poppet Valve",
    );
    let actuator = part("vt_actuator", &[("speed_drive", ch(SHAFT_DRIVE))]);
    expect(
        "actuator with nothing wired",
        &actuator,
        true,
        "the actuator is not wired to a valve: connect 'valve' to the 'actuator' interface of a Poppet Valve",
    );
    expect(
        "actuator on a shaft timing without a shaft",
        &actuator,
        true,
        "the shaft timing needs a shaft wired to the 'timing' interface (or choose the speed function)",
    );
}

#[test]
fn complete_chain_has_no_issue() {
    // cam -> tappet -> valve with its spring: the control model of the rules above
    let mut b = B::new("complete valvetrain", "");
    let cam = b.add("vt_cam", "Cam", 0.0, 0.0, &[]);
    let tappet = b.add("vt_tappet", "Tappet", 200.0, 0.0, &[]);
    let valve = b.add("vt_valve", "Valve", 400.0, 0.0, &[]);
    let spring = b.add("vt_spring", "Spring", 400.0, 200.0, &[]);
    b.con(cam, "follower", tappet, "in");
    b.con(tappet, "out", valve, "in");
    b.con(spring, "valve", valve, "spring");
    b.p.study.kind = StudyKind::Transient;
    let issues = validate(&b.p);
    assert!(issues.is_empty(), "complete valvetrain: expected no issue, got {:#?}", listing(&b.p));
}
