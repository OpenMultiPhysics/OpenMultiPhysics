//! The model check names the problem for misuse of the newer component kinds and Run Setup options: each bad model below
//! must produce an issue (error or warning, as stated) whose text contains the quoted fragment, so that a user or the
//! assistant can fix it. Structural check of `omp::validate::validate`, no numerical reference. The fragments are the
//! messages of the checks in `validate.rs`, `pde/*`, `rom/couple.rs` and `hyd/mod.rs`.

use crate::common::*;
use omp::demos::{fc, txt};
use omp::rom::io::RomFile;
use omp::rom::linalg::DMat;
use omp::rom::{ReducedSystem, TimeMode};
use omp::validate::validate;

/// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
fn expect(what: &str, p: &Project, error: bool, needle: &str) {
    let issues = validate(p);
    assert!(
        issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
        "{what}: expected {} containing '{needle}', got {:#?}",
        if error { "an error" } else { "a warning" },
        issues
            .iter()
            .map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg))
            .collect::<Vec<_>>()
    );
}

fn with(kind: &str, study: StudyKind, params: &[(&str, Value)]) -> B {
    let mut b = B::new("bad model", "");
    b.add(kind, "C", 0.0, 0.0, params);
    b.p.study.kind = study;
    b
}

fn one_state_rom() -> String {
    let mut sys = ReducedSystem::linear(
        "lag",
        DMat::from_rows(&[vec![-1.0]]).unwrap(),
        DMat::from_rows(&[vec![1.0]]).unwrap(),
        TimeMode::Continuous { max_step: 0.0 },
    );
    sys.outputs.names = vec!["heat flow".into()];
    sys.outputs.units = vec!["W".into()];
    sys.input_units = vec!["K".into()];
    serde_json::to_string(&RomFile::System(sys)).unwrap()
}

/// Flow source -> pipe -> reservoir with the given pipe attributes (Transient study).
fn pipe_line(params: &[(&str, Value)]) -> Project {
    let mut b = B::new("pipe", "");
    let src = b.add("hyd_ambient", "Source", 0.0, 0.0, &[("mode", ch("Flow source"))]);
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, params);
    let out = b.add("hyd_ambient", "Outlet", 400.0, 0.0, &[]);
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", out, "node");
    b.p.study.kind = StudyKind::Transient;
    b.p
}

#[test]
fn solid_toolkit_misuse() {
    // wrong study kind
    expect(
        "solid_elastic_2d in a Transient study",
        &with("solid_elastic_2d", StudyKind::Transient, &[]).p,
        true,
        "needs a Static or Modal study",
    );
    expect(
        "solid_crack_2d in a Modal study",
        &with("solid_crack_2d", StudyKind::Modal, &[]).p,
        true,
        "needs a Static study",
    );
    // mixed with a component of another kind
    let mut b = with("solid_elastic_2d", StudyKind::Static, &[]);
    b.add("body", "Body", 200.0, 0.0, &[]);
    expect(
        "solid_elastic_2d next to a body",
        &b.p,
        false,
        "coexists with other physics and will run as a companion standalone analysis",
    );
}

#[test]
fn vibroacoustic_cavity_misuse() {
    // not wired to a flexible wall, and not a Modal study
    let p = with("vibroacoustic_cavity", StudyKind::Static, &[]).p;
    expect("cavity without a wall", &p, true, "'body' interface must be wired to the FE shell or solid part");
    expect("cavity in a Static study", &p, true, "runs in the Modal study");
}

#[test]
fn twofluid_flow_misuse() {
    expect(
        "two-phase flow in a Static study",
        &with("fvm_twofluid_2d", StudyKind::Static, &[]).p,
        true,
        "needs a Transient study",
    );
    let mut b = with("fvm_twofluid_2d", StudyKind::Transient, &[]);
    b.add("body", "Body", 200.0, 0.0, &[]);
    expect(
        "two-phase flow next to a body",
        &b.p,
        false,
        "coexists with other components: it will run as a companion standalone solver",
    );
}

#[test]
fn pde_field_without_domain() {
    let p = with("pde_field_2d", StudyKind::Static, &[("shape", ch("Geometry"))]).p;
    expect("pde_field_2d with shape Geometry and no asset", &p, true, "needs a bound 2D geometry asset");
}

#[test]
fn rom_thermal_interface_count() {
    // the ROM has one temperature input: 'heat1' unwired is an error, a wired 'heat2' is reported as unused
    let rom = |wired: &[&str]| {
        let mut b = B::new("rom", "");
        let r = b.add(
            "rom_thermal",
            "ROM",
            200.0,
            0.0,
            &[("source", ch("Embedded in the model")), ("rom_data", txt(&one_state_rom()))],
        );
        for (k, name) in wired.iter().enumerate() {
            let t = b.add("th_temperature", &format!("T{k}"), 0.0, 100.0 * k as f32, &[("T", fc(300.0))]);
            b.con(r, name, t, "node");
        }
        b.p.study.kind = StudyKind::Transient;
        b.p
    };
    expect("ROM with heat1 unwired", &rom(&[]), true, "interface heat1 is not wired");
    expect(
        "ROM with too many heat interfaces",
        &rom(&["heat1", "heat2"]),
        false,
        "interface heat2 is wired but the ROM has only 1 inputs",
    );
}

#[test]
fn rigid_couplings_report_bad_attributes_and_wiring() {
    for kind in ["fe_rbe2", "fe_rbe3"] {
        expect(&format!("{kind} unconnected"), &with(kind, StudyKind::Static, &[]).p, true, "must be connected");
    }
    let mut b = with("fe_rbe2", StudyKind::Static, &[("cm", txt("7"))]);
    expect("fe_rbe2 with cm = 7", &b.p, true, "must be a non-empty set of the digits 1-6");
    b.p.set(1, "cm", txt(""));
    expect("fe_rbe2 with an empty cm", &b.p, true, "must be a non-empty set of the digits 1-6");
}

#[test]
fn pipe_user_code_hooks_report_errors() {
    // builtin:pi has omp_init (four parameters: kp, ki, u_min, u_max) but no omp_htc: without the parameters its omp_init
    // already fails (status 2), and the check reports that before it looks for the entry point
    let wrong_entry = pipe_line(&[
        ("htc_model", ch("User code (omp_htc)")),
        ("htc_module", txt("builtin:pi")),
        ("htc_params", txt("1, 0, -1, 1")),
    ]);
    expect("htc module without omp_htc", &wrong_entry, true, "does not export 'omp_htc'");
    let no_module = pipe_line(&[("corr", ch("User code (omp_friction)")), ("friction_module", txt(""))]);
    expect("empty friction module", &no_module, true, "no user-code module for the friction factor");
}

#[test]
fn run_setup_options_report_errors() {
    let base = || {
        let mut b = B::new("run setup", "");
        b.add("body", "Body", 0.0, 0.0, &[]);
        b.p.study.kind = StudyKind::Transient;
        b.p
    };
    let mut p = base();
    p.study.auto_stop_periodic = true;
    p.study.periodic_period = 1.0;
    p.study.periodic_tol = 0.0;
    expect("periodic stop with tolerance 0", &p, true, "the tolerance must be positive");

    let mut p = base();
    p.study.save_checkpoint_file = std::env::temp_dir().display().to_string();
    expect("checkpoint written to a folder", &p, true, "is not a file name");

    let mut p = base();
    p.study.explicit_lumping = true;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    expect("lumping with an implicit integrator", &p, false, "only applies to the explicit integrators");
}
