#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Open-end terminations of a quarter-wave air column in the frequency domain: a 0.5 m, 100 mm pipe closed at the source end (a non-anechoic volume-velocity source)
/// and ending in a Gas Ambient whose termination is the case choice: unflanged pipe, flanged pipe (both with the radiation impedance of Levine and Schwinger, 1948)
/// or the ideal pressure release p = 0. The open end acts as a longer tube by the end correction delta (unflanged 0.6133 a, flanged 0.8216 a for ka << 1, a = 50 mm; Levine and
/// Schwinger, Phys. Rev. 73, 383; Norris and Sheng, J. Sound Vib. 135, 1989), so the resonances of the column are f_n = (2n - 1) c / (4 (L + delta)).
pub fn build() -> Project {
    let mut b = B::new(
        "Open-end terminations of a quarter-wave pipe - unflanged, flanged and pressure release (cases)",
        concat!(
            "A 0.5 m air pipe (100 mm bore, 300 K, lossless, 50 cells) is closed at end a by a volume-velocity source and ends in a Gas Ambient with the termination 'Open end (unflanged)', 'Open end (flanged)' or 'Pressure release (p = 0)' (cases). The frequency study sweeps 50 to 700 Hz in 0.25 Hz steps and the pressure at the source shows the resonances of the quarter-wave column, f_n = (2n - 1) c/(4 (L + delta)).
",
            "Analytic check (Levine and Schwinger 1948; Norris and Sheng 1989): the ideal pressure release has delta = 0, so f_1 = c/(4 L) = 173.9 Hz for c = 347.8 m/s (simulated 174.0 Hz, third resonance 521.75 Hz = 3.00 f_1, with a resonance amplitude of 6 kPa limited only by the 0.25 Hz grid). The unflanged end has delta = 0.6133 a = 30.7 mm: f_1 = 163.9 Hz and f_3 = 491.7 Hz (simulated 164.0 and 492.0 Hz, end correction 30.5 mm = 0.61 a from the shift of f_1). The flanged end has delta = 0.8216 a = 41.1 mm: f_1 = 160.7 Hz and f_3 = 482.1 Hz (simulated 160.75 and 483.0 Hz, end correction 41.2 mm = 0.82 a). The open ends also radiate: the low-frequency radiation resistance of a flanged end is twice that of an unflanged one ((ka)^2/2 against (ka)^2/4 times rho c/S), so the resonance peak of the source pressure is 934 Pa unflanged and 499 Pa flanged (ratio 1.87, the expected 2 times (160.75/164.0)^2 = 1.92), and 6.0 kPa for the lossless pressure release, which radiates nothing.",
        ),
    );
    let source = b.add(
        "gas_source",
        "Source",
        100.0,
        100.0,
        &[
            ("q_amp", n(0.0001)),
            ("anechoic", no()),
        ],
    );
    let pipe = b.add(
        "gas_pipe",
        "Pipe",
        300.0,
        100.0,
        &[
            ("length", n(0.5)),
            ("d_a", n(0.1)),
            ("d_b", n(0.1)),
            ("ncells", i(50)),
            ("losses", no()),
            ("T0", n(300.0)),
        ],
    );
    let open_end = b.add(
        "gas_ambient",
        "Open end",
        500.0,
        100.0,
        &[
            ("term", Value::Param("term".into())),
            ("T", fc(300.0)),
        ],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        300.0,
        260.0,
        &[
        ],
    );
    b.con(source, "node", pipe, "a");
    b.con(pipe, "b", open_end, "node");
    b.p.cases.cases = vec![Case { name: "Unflanged".into(), active: true }, Case { name: "Flanged".into(), active: true }, Case { name: "Pressure release".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "term".into(), description: String::new(), options: vec!["Open end (unflanged)".into(), "Open end (flanged)".into(), "Pressure release (p = 0)".into()], values: vec!["Open end (unflanged)".into(), "Open end (flanged)".into(), "Pressure release (p = 0)".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Frequency;
s.gravity = [0.0, 0.0, 0.0];
s.f_min = 50.0;
s.f_max = 700.0;
s.n_freq = 2601;
s.freq_log = false;
    b.p
}
