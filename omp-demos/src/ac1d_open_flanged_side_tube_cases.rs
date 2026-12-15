#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A 40 mm duct with a 0.25 m long, 20 mm diameter side tube that is either closed (quarter-wave resonator) or open to the surroundings in an infinite flange.
/// Closed: f = (2n - 1) c/(4L). Open flanged: f_n = n c/(2 (L + 0.8216 a)).
pub fn build() -> Project {
    let mut b = B::new(
        "Side tube on a duct - closed quarter-wave and open flanged branch (cases)",
        "A 40 mm diameter duct (0.3 m inlet and outlet pieces, anechoic termination, air at 20 °C) carries a 20 mm diameter side tube of 0.25 m. The end of the side tube is the case parameter: 'Closed (quarter-wave resonator)' and 'Open (flanged)', where the tube opens into an infinite flange and its input impedance follows from the flanged piston radiation impedance Z = (rho c/S)(R1(2ka) + j X1(2ka)), R1 = 1 - 2 J1(2ka)/(2ka), X1 = 2 H1(2ka)/(2ka) (Struve function H1). Frequency study 100-2500 Hz in 1 Hz steps. Checks: the closed tube short-circuits the main duct at f = c/(4L) = 343 Hz, 1030 Hz and 1716 Hz (peaks of the lossless transmission loss are limited only by the grid, 41.2 dB at 343 Hz). The open tube resonates as a half-wave tube, f_n = n c/(2 L_eff), with the flange end correction L_eff = L + 0.8216 a = 0.2582 m (Norris and Sheng 1989 low-frequency limit, a = 10 mm): 664.6 / 1329.3 / 1993.9 Hz; the run gives TL peaks at 664 Hz (25.16 dB), 1329 Hz (14.71 dB) and 1996 Hz (9.79 dB). The peak height is finite because the branch ends in the radiation resistance: with Z_in = (rho c/S_b)(ka)^2/2 at resonance, TL = 20 log10(1 + (S_b/S_m)/(ka)^2) = 25.1 dB at 664.6 Hz (S_b/S_m = 1/4, ka = 0.1217). A transfer-matrix calculation with the exact flanged impedance written independently gives the peaks 664.1 Hz (25.17 dB), 1329.0 Hz (14.71 dB) and 1995.5 Hz (9.79 dB).",
    );
    let src = b.add("duct_source", "Source", 100.0, 110.0, &[("T", n(293.15))]);
    let inlet = b.add(
        "duct_pipe",
        "Inlet",
        290.0,
        110.0,
        &[("d", n(0.04)), ("len", n(0.3))],
    );
    let branch = b.add(
        "duct_stub",
        "Side tube",
        480.0,
        110.0,
        &[
            ("d", n(0.02)),
            ("len", n(0.25)),
            ("end", Value::Param("end".into())),
            ("end_corr", n(0.0)),
            ("losses", ch("None")),
        ],
    );
    let outlet = b.add(
        "duct_pipe",
        "Outlet",
        670.0,
        110.0,
        &[("d", n(0.04)), ("len", n(0.3))],
    );
    let term = b.add(
        "duct_end",
        "Termination",
        860.0,
        110.0,
        &[("end", ch("Anechoic"))],
    );
    b.con(src, "out", inlet, "in");
    b.con(inlet, "out", branch, "in");
    b.con(branch, "out", outlet, "in");
    b.con(outlet, "out", term, "in");
    let opts = ["Closed (quarter-wave resonator)", "Open (flanged)"];
    b.p.cases.cases = ["Closed", "Open"]
        .iter()
        .map(|c| Case {
            name: c.to_string(),
            active: true,
        })
        .collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "end".into(),
        description: "end of the side tube".into(),
        options: opts.iter().map(|s| s.to_string()).collect(),
        values: opts.iter().map(|s| s.to_string()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 100.0;
    s.f_max = 2500.0;
    s.n_freq = 2401;
    s.freq_log = false;
    b.p
}
