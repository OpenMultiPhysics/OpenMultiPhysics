//! Grid refinement options of the lattice Boltzmann domain (`omp-lbm`): the domain switch `refine` (default on), its three
//! numbers `refine_target` (cells across an object below which the object gets a box, default 40), `refine_margin`
//! (box margin in object sizes, default 0.5) and `refine_budget` (fine cells as a multiple of the base cells, default 2),
//! and the per-object choice `refine` of `cfd_body`, `cfd_rotor` and `cfd_probe` ("Domain setting" by default, "Refine" or
//! "No refinement" to override the domain). Model-check rules: one warning when the domain switch is off, and an error for a
//! negative or non-finite number (zero is allowed: a budget of 0 drops every box).
//!
//! This test pins the interface of the options, not the boxes the helper builds from them: no assertion here looks at a
//! box, a level or a refinement line of the run log.
//!
//! 1. `refine_defaults_in_the_library`: the defaults above, and "Probe sampling" and "Subgrid model" at their defaults
//!    ("Interpolated", "Automatic"), read from the component library; a model built from the library defaults passes the
//!    model check without a warning about refinement.
//! 2. `refine_off_warns_once`: `refine` off gives exactly one model-check warning, "Grid refinement is off", and none
//!    when it is on; the warning is not an error.
//! 3. `negative_refinement_numbers_are_errors`: -1 for each of the three numbers gives exactly one error that names the
//!    number, 0 and a positive value give none.
//! 4. `per_object_refine_option_on_body_and_probe`: the fixed cylinder of the example `cfd_cylinder_2d` (a `cfd_body` and
//!    a `cfd_probe`) with each option on the body and on the probe passes the model check without error and warning
//!    about refinement and runs to its end (0.2 s: finite drag, time steps taken).
//! 5. `per_object_refine_option_on_rotor`: the same for the `cfd_rotor` of `cfd_rotor_models_cases` (resolved blades on a
//!    coarse lattice, 0.02 s).
//!
//! Skipped (tests 4 and 5, the runs) when `omp-lbm` is not installed or finds no compute device.

use crate::common::*;
use omp::validate::validate;

const DOMAIN: &str = "cfd_domain";

/// Default value of attribute `key` of component kind `kind` in the library.
fn library_default(kind: &str, key: &str) -> Value {
    omp::library::def(kind)
        .unwrap_or_else(|| panic!("no component kind {kind}"))
        .params
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("{kind} has no attribute {key}"))
        .default
        .clone()
}

fn is_refine_warning(msg: &str) -> bool {
    msg.contains("Grid refinement is off")
}

/// Number of warnings (not errors) of the model check about the domain refinement switch.
fn refine_warnings(p: &Project) -> usize {
    validate(p).iter().filter(|i| !i.error && is_refine_warning(&i.msg)).count()
}

/// Errors of the model check, as messages.
fn errors(p: &Project) -> Vec<String> {
    validate(p).iter().filter(|i| i.error).map(|i| i.msg.clone()).collect()
}

/// The fixed cylinder of the example `cfd_cylinder_2d` (a body and a probe) on a coarse lattice, a short run.
fn cylinder() -> Project {
    let mut p = demo_id("cfd_cylinder_2d");
    set_attr(&mut p, DOMAIN, "frame_px", i(32));
    p.study.t_end = 0.2;
    p
}

/// The resolved-blade propeller of `cfd_rotor_models_cases` on a coarse lattice, a short run.
fn propeller() -> Project {
    let mut p = demo_id("cfd_rotor_models_cases");
    set_attr(&mut p, "cfd_rotor", "model", ch("Resolved blades (re-voxelized mesh)"));
    set_attr(&mut p, DOMAIN, "cells", i(101));
    set_attr(&mut p, DOMAIN, "frame_px", i(32));
    set_attr(&mut p, DOMAIN, "vol_cells", i(0));
    p.study.t_end = 0.02;
    p
}

#[test]
fn refine_defaults_in_the_library() {
    assert_eq!(library_default(DOMAIN, "refine"), Value::Bool(true), "domain 'refine'");
    assert_eq!(library_default(DOMAIN, "refine_target"), Value::Num(40.0), "domain 'refine_target'");
    assert_eq!(library_default(DOMAIN, "refine_margin"), Value::Num(0.5), "domain 'refine_margin'");
    assert_eq!(library_default(DOMAIN, "refine_budget"), Value::Num(2.0), "domain 'refine_budget'");
    for kind in ["cfd_body", "cfd_rotor", "cfd_probe"] {
        assert_eq!(library_default(kind, "refine"), Value::Choice("Domain setting".into()), "{kind} 'refine'");
    }
    assert_eq!(library_default(DOMAIN, "probe_sampling"), Value::Choice("Interpolated".into()), "domain 'probe_sampling'");
    assert_eq!(library_default(DOMAIN, "subgrid"), Value::Choice("Automatic".into()), "domain 'subgrid'");

    // the example, which leaves the options at their defaults, has no warning about refinement and no error
    let p = cylinder();
    assert_eq!(refine_warnings(&p), 0, "refinement warning on the default model");
    let errs = errors(&p);
    assert!(errs.is_empty(), "model check errors of the default cylinder: {errs:?}");
}

#[test]
fn refine_off_warns_once() {
    let mut p = cylinder();
    set_attr(&mut p, DOMAIN, "refine", b(true));
    assert_eq!(refine_warnings(&p), 0, "warning with 'refine' on");

    set_attr(&mut p, DOMAIN, "refine", b(false));
    assert_eq!(refine_warnings(&p), 1, "warnings with 'refine' off");
    let errs = errors(&p);
    assert!(errs.is_empty(), "'refine' off must stay a warning, errors: {errs:?}");
}

#[test]
fn negative_refinement_numbers_are_errors() {
    for (key, name) in [
        ("refine_target", "Refinement target"),
        ("refine_margin", "Refinement box margin"),
        ("refine_budget", "Refinement budget"),
    ] {
        // zero and a positive value are fine (a budget of 0 drops every box, a target of 0 asks for none)
        for ok in [0.0, 3.0] {
            let mut p = cylinder();
            set_attr(&mut p, DOMAIN, key, n(ok));
            let errs = errors(&p);
            assert!(errs.is_empty(), "{key} = {ok}: errors {errs:?}");
        }
        let mut p = cylinder();
        set_attr(&mut p, DOMAIN, key, n(-1.0));
        let errs = errors(&p);
        assert_eq!(errs.len(), 1, "{key} = -1: errors {errs:?}");
        assert!(errs[0].contains(name), "{key} = -1: the error should name '{name}': {}", errs[0]);
        // the switch of the numbers does not depend on them: still no warning about the domain switch
        assert_eq!(refine_warnings(&p), 0, "{key} = -1: refinement warning");
    }
}

/// Final drag coefficient of the cylinder and time steps taken: the run reached its end with a flow.
fn assert_ran_cylinder(r: &CaseResult, what: &str) {
    let cd = *channel(r, "Cylinder", "drag coefficient C_d").last().unwrap();
    assert!(cd.is_finite(), "{what}: drag coefficient {cd}");
    let steps = *channel(r, "Wind tunnel", "LBM time steps").last().unwrap();
    assert!(steps > 100.0, "{what}: {steps} LBM time steps");
    let t_end = *r.time.last().unwrap();
    assert!(t_end >= 0.18 && t_end <= 0.2 + 1e-9, "{what}: run ended at {t_end} s");
}

#[test]
fn per_object_refine_option_on_body_and_probe() {
    // each option once on the body and once on the probe: the model check accepts it ...
    let options = [
        ("cfd_body", "refine", "Refine"),
        ("cfd_body", "refine", "No refinement"),
        ("cfd_probe", "refine", "Refine"),
        ("cfd_probe", "refine", "No refinement"),
    ];
    let models: Vec<(String, Project)> = options
        .iter()
        .map(|(kind, key, option)| {
            let mut p = cylinder();
            set_attr(&mut p, kind, key, ch(option));
            (format!("{kind} '{option}'"), p)
        })
        .collect();
    for (what, p) in &models {
        let errs = errors(p);
        assert!(errs.is_empty(), "{what}: model check errors {errs:?}");
        assert_eq!(refine_warnings(p), 0, "{what}: refinement warning");
    }
    // ... and the run goes through
    if !crate::common::require_lbm() {
        return;
    }
    for (what, p) in &models {
        assert_ran_cylinder(&run(p, 0), what);
    }
}

#[test]
fn per_object_refine_option_on_rotor() {
    let options = [("cfd_rotor", "refine", "Refine"), ("cfd_rotor", "refine", "No refinement")];
    let models: Vec<(String, Project)> = options
        .iter()
        .map(|(kind, key, option)| {
            let mut p = propeller();
            set_attr(&mut p, kind, key, ch(option));
            (format!("{kind} '{option}'"), p)
        })
        .collect();
    for (what, p) in &models {
        let errs = errors(p);
        assert!(errs.is_empty(), "{what}: model check errors {errs:?}");
        assert_eq!(refine_warnings(p), 0, "{what}: refinement warning");
    }
    if !crate::common::require_lbm() {
        return;
    }
    for (what, p) in &models {
        let r = run(p, 0);
        let steps = *channel(&r, "Test section", "LBM time steps").last().unwrap();
        assert!(steps > 10.0, "{what}: {steps} LBM time steps");
        let t_end = *r.time.last().unwrap();
        assert!(t_end >= 0.018 && t_end <= 0.02 + 1e-9, "{what}: run ended at {t_end} s");
    }
}
