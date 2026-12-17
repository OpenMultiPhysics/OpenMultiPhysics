//! A run restarted from a state checkpoint continues the run that was stopped.
//!
//! Reference: the uninterrupted run. For the domains whose state is stored in the checkpoint
//! (thermal mass temperature, gas volume pressure and temperature, shaft speed) the restarted
//! second half must reproduce the second half of the continuous run, because all three are
//! one-step implicit ODE integrations whose state at the restart instant is the whole memory.
//! The analytic cross-check of each part (so that "equal" is not "equally wrong"):
//!   * thermal block, C = 10 J/K through R = 0.5 K/W to 300 K, T0 = 400 K, tau = RC = 5 s:
//!     T(t) = 300 + 100 exp(-t/5), T(8 s) = 320.19 K;
//!   * shaft, J = 0.5 kg m^2 with a viscous drag c = 0.25 N m s/rad, omega0 = 20 rad/s:
//!     omega(t) = 20 exp(-c t / J), omega(8 s) = 0.3663 rad/s;
//!   * the gas tank is the `gas_blowdown` example (10 L air, 10 bar, 300 K, 5 mm orifice, choked flow
//!     until the tank reaches the critical ratio): its final pressure is ambient, 101325 Pa.
//! The checkpoint is taken from the last output sample, so the stop time is a multiple of out_dt
//! (4 s = 80 x 0.05 s). The restart run starts at t = 0 again, so sample i of the restart is
//! sample n + i of the continuous run, with n the index of t = 4 s.
//!
//! Tolerance: 1e-6 of the range of each channel over the second half. The checkpoint stores
//! full-precision doubles and the integrators are one-step, so the expected difference is round-off
//! level; 1e-6 leaves room for the solver's own convergence tolerance. Channels that are
//! instantaneous flows, not states (mass flow), are compared from the second sample on.
//!
//! Domains the checkpoint does not store (rigid-body mechanics, finite elements) restart from their
//! initial state. The second test states what the model check must then say: a model that restarts
//! mechanics from a checkpoint without mechanical states needs a warning, because the run would
//! otherwise silently begin that part from rest.

use crate::common::*;
use omp::run::{SimCheckpoint, save_checkpoint};
use std::path::PathBuf;

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        Temp(std::env::temp_dir().join(format!("omp_ckpt_{}_{}.omps", tag, std::process::id())))
    }
    fn s(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Gas blowdown, a cooling thermal block and a decelerating shaft in one model (three domains that
/// do not interact, so each has its own analytic solution).
fn combo() -> Project {
    let mut p = demo_id("gas_blowdown");
    p.name = "restart combo".into();
    let blk = p.add("th_mass", [118.0, 400.0]);
    let wall = p.add("th_conduction", [290.0, 400.0]);
    let amb = p.add("th_temperature", [462.0, 400.0]);
    let rot = p.add("shaft", [118.0, 560.0]);
    let drag = p.add("torsion_spring", [290.0, 560.0]);
    for (id, nm) in [(blk, "Block"), (wall, "Wall"), (amb, "Ambient"), (rot, "Rotor"), (drag, "Drag")] {
        p.rename(id, nm);
    }
    let set = |p: &mut Project, id: u32, k: &str, v: Value| {
        p.comp_mut(id).unwrap().params.insert(k.into(), v);
    };
    set(&mut p, blk, "c", n(10.0));
    set(&mut p, blk, "T0", n(400.0));
    set(&mut p, wall, "mode", ch("Thermal resistance"));
    set(&mut p, wall, "r", n(0.5));
    set(&mut p, amb, "T", f(FnSpec::Const { v: 300.0 }));
    set(&mut p, rot, "inertia", n(0.5));
    set(&mut p, rot, "speed0", n(20.0));
    set(&mut p, drag, "k", n(0.0));
    set(&mut p, drag, "c", n(0.25));
    p.connect((blk, "node"), (wall, "a"));
    p.connect((wall, "b"), (amb, "node"));
    p.connect((rot, "shaft"), (drag, "A"));
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    p.study.t_end = 8.0;
    p.study.dt = 0.005;
    p.study.out_dt = 0.05;
    p
}

#[test]
fn restart_from_checkpoint_equals_continuous_run() {
    let cp = Temp::new("combo");
    let full = run(&combo(), 0);

    let mut first = combo();
    first.study.t_end = 4.0;
    first.study.save_checkpoint_file = cp.s();
    let a = run(&first, 0);
    assert!(cp.0.is_file(), "checkpoint '{}' was not written", cp.0.display());
    let saved = omp::run::load_checkpoint(&cp.0).expect("checkpoint reads back");
    assert_eq!(
        (saved.thermal_temps.len(), saved.gas_states.len(), saved.shaft_speeds.len()),
        (1, 1, 1),
        "stored states: {saved:?}"
    );
    assert!((saved.time - 4.0).abs() < 1e-6, "checkpoint time {} s, expected 4 s", saved.time);

    let mut second = combo();
    second.study.t_end = 4.0;
    second.study.restart_file = cp.s();
    let b = run(&second, 0);

    // independent physics of the continuous run
    let t_end = *full.time.last().unwrap();
    let t_block = 300.0 + 100.0 * (-t_end / 5.0).exp();
    close(last(&full, "Block", "temperature"), t_block, 0.05, "continuous run: block temperature at 8 s");
    let w_end = 20.0 * (-0.25 / 0.5 * t_end).exp();
    close(last(&full, "Rotor", "speed"), w_end, 0.01, "continuous run: shaft speed at 8 s");
    close(last(&full, "Tank", "pressure"), 101_325.0, 300.0, "continuous run: tank pressure at the end");

    // restart sample i is continuous sample n + i
    let n0 = a.time.len() - 1;
    assert!((full.time[n0] - 4.0).abs() < 1e-6, "continuous sample {n0} is at t = {}", full.time[n0]);
    assert_eq!(
        b.time.len(),
        full.time.len() - n0,
        "restart samples {}, continuous second half {}",
        b.time.len(),
        full.time.len() - n0
    );
    let checks: [(&str, &str, usize); 6] = [
        ("Block", "temperature", 0),
        ("Rotor", "speed", 0),
        ("Tank", "pressure", 0),
        ("Tank", "temperature", 0),
        ("Tank", "mass", 0),
        ("Orifice", "mass flow", 1),
    ];
    for (comp, name, first_sample) in checks {
        let c = channel(&full, comp, name);
        let r = channel(&b, comp, name);
        let tail = &c[n0..];
        let range =
            tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - tail.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(range > 0.0, "{comp}:{name} does not change in the second half; the comparison would prove nothing");
        for i in first_sample..r.len() {
            let err = (r[i] - tail[i]).abs() / range;
            assert!(
                err <= 1e-6,
                "{comp}:{name} sample {i} (t = {:.3} s after restart): restart {:.9e}, continuous {:.9e}, error {err:.2e} of range {range:.3e}",
                b.time[i],
                r[i],
                tail[i]
            );
        }
    }
}

/// The restart replaces the stored initial conditions, nothing else: a run restarted from the
/// checkpoint of a stopped run starts from the stored states and not from the model's own.
#[test]
fn restart_starts_from_the_stored_states() {
    let cp = Temp::new("start");
    let mut first = combo();
    first.study.t_end = 4.0;
    first.study.save_checkpoint_file = cp.s();
    let a = run(&first, 0);
    let mut second = combo();
    second.study.t_end = 0.5;
    second.study.restart_file = cp.s();
    let b = run(&second, 0);
    // first sample of the restart equals last sample of the first run (checkpoint is that sample)
    for (comp, name) in [("Block", "temperature"), ("Rotor", "speed"), ("Tank", "pressure"), ("Tank", "temperature")] {
        let want = last(&a, comp, name);
        let got = channel(&b, comp, name)[0];
        assert_rel_close(got, want, 1e-9, &format!("{comp}:{name} at the restart instant"));
    }
    // and not the model's own initial state (400 K, 20 rad/s, 10 bar)
    assert!(channel(&b, "Block", "temperature")[0] < 360.0, "the block restarted at its initial temperature");
    assert!(channel(&b, "Tank", "pressure")[0] < 5.0e5, "the tank restarted at its initial pressure");
}

/// A checkpoint holds no state of rigid-body mechanics or finite elements. A model that has such a
/// domain and a restart file must say so in its model check: the mechanical part would begin at its
/// initial configuration while the thermal part continues, which is a different run from the one
/// that was stopped.
#[test]
fn model_check_warns_that_mechanics_is_not_restored() {
    let mut p = demo("Slider-crank");
    let blk = p.add("th_mass", [0.0, 600.0]);
    p.rename(blk, "RestartBlock");
    let cp = Temp::new("mech");
    let state = SimCheckpoint {
        version: 1,
        time: 1.0,
        project_name: p.name.clone(),
        case_name: "Case 1".into(),
        thermal_temps: vec![("RestartBlock".into(), 350.0)],
        circuit_states: vec![],
        gas_states: vec![],
        shaft_speeds: vec![],
        channels_final: vec![],
    };
    save_checkpoint(&cp.0, &state).expect("write checkpoint");
    p.study.restart_file = cp.s();
    let msgs = validation_texts(&p);
    let said = msgs.iter().any(|m| {
        let l = m.to_lowercase();
        l.contains("restart")
            && (l.contains("mechanic")
                || l.contains("not restored")
                || l.contains("not stored")
                || l.contains("initial state")
                || l.contains("rigid"))
    });
    assert!(
        said,
        "restart file set on a model with rigid-body mechanics, which the checkpoint does not store, and the model check does not say that the mechanical state starts from its initial configuration. Messages: {msgs:#?}"
    );
}
