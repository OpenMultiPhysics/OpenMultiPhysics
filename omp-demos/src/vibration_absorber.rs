//! Tuned vibration absorber in the frequency domain.
#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Tuned vibration absorber (frequency response)",
        "Steady-state frequency-domain study of a machine (100 kg on a 400 kN/m mount, natural frequency ≈ 10 Hz) shaken by a harmonic force of 100 N, with a tuned absorber (5 kg on a 20 kN/m spring, also tuned to ≈ 10 Hz). The machine's response has an anti-resonance at the absorber frequency, where the absorber cancels the excitation, flanked by two resonance peaks (Den Hartog). Spectra tab: displacement, velocity and acceleration amplitudes and phases of both masses; Modes tab: the operating deflection shapes at the two peaks.",
    );
    let gnd = b.add("ground", "Ground", 120.0, 420.0, &[]);
    let m1 = b.add("body", "Machine", 320.0, 260.0, &[("mass", n(100.0)), ("pos", v3(0.0, 0.0, 0.5))]);
    b.set_geom(m1, box_asset("Machine", [0.0; 3], [0.6, 0.4, 0.3], [0.0; 3]));
    let m2 = b.add("body", "Absorber", 320.0, 100.0, &[("mass", n(5.0)), ("pos", v3(0.0, 0.0, 0.9))]);
    b.set_geom(m2, box_asset("Absorber", [0.0; 3], [0.15, 0.15, 0.1], [0.0; 3]));
    let k1 = b.add("tsda", "Mount", 220.0, 340.0, &[("pa", v3(0.0, 0.0, 0.35)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(4e5)), ("c", n(200.0)), ("l0", n(0.35))]);
    b.con(k1, "A", m1, "frame");
    b.con(k1, "B", gnd, "frame");
    let k2 = b.add("tsda", "Absorber spring", 220.0, 180.0, &[("pa", v3(0.0, 0.0, 0.85)), ("pb", v3(0.0, 0.0, 0.65)), ("k", n(2e4)), ("c", n(5.0)), ("l0", n(0.2))]);
    b.con(k2, "A", m2, "frame");
    b.con(k2, "B", m1, "frame");
    for (m, name, y) in [(m1, "Guide 1", 300.0), (m2, "Guide 2", 140.0)] {
        let g = b.add("prismatic", name, 470.0, y, &[("axis", v3(0.0, 0.0, 1.0)), ("loc_mode", ch("Relative to A"))]);
        b.con(g, "A", m, "frame");
        b.con(g, "B", gnd, "frame");
    }
    let f = b.add("force", "Unbalance", 470.0, 400.0, &[("dir", v3(0.0, 0.0, 100.0))]);
    b.con(f, "to", m1, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 2.0;
    s.f_max = 25.0;
    s.n_freq = 400;
    s.loss_factor = 0.0;
    b.p
}
