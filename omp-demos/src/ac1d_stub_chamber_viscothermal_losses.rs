#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A closed 20 mm quarter-wave side branch followed by a 120 mm expansion chamber; the viscothermal loss model of the two elements (none, Kirchhoff, LNS) is the case parameter.
pub fn build() -> Project {
    let mut b = B::new(
        "Quarter-wave stub and expansion chamber - lossless, Kirchhoff and LNS viscothermal losses",
        "A 40 mm duct carries a closed side branch (stub, 20 mm diameter, 0.25 m) and then an expansion chamber (40 mm inlet and outlet, 120 mm chamber, 0.3 m) to an anechoic end. The loss model of both elements is a case parameter: none, the Kirchhoff boundary layer attenuation of a wide duct, and the full low-reduced-frequency (LNS, Zwikker-Kosten / Stinson) solution of the narrow tube. Frequency study 100-1200 Hz. Checks: (1) the closed stub is a quarter-wave resonator at f = c/(4L) = 343.2/(4·0.25) = 343 Hz; without losses its transmission loss is unbounded at the resonance (a lossless side branch short-circuits the main duct: the grid peak is 40.2 dB at 1029.5 Hz = 3c/(4L), limited only by the 0.5 Hz frequency resolution); (2) with losses the resonance peaks are bounded by the wall boundary layer: the TL peak is 16.43 dB at 341.5 Hz (Kirchhoff) and 16.34 dB at 342.0 Hz (LNS), the two loss models agreeing within 0.1 dB at this tube radius (the viscous boundary layer, about 0.1 mm thick at 343 Hz, is thin against the 10 mm radius); (3) outside the resonances the loss models change the mean TL by less than 0.05 dB (9.25, 9.30 and 9.28 dB mean over the band).",
    );
    let c1 = b.add("duct_source", "Source", 118.0, 110.0, &[("T", n(293.15))]);
    let c2 = b.add("duct_pipe", "Inlet", 290.0, 110.0, &[("d", n(0.04)), ("len", n(0.3))]);
    let c3 = b.add(
        "duct_stub",
        "QuarterWave",
        462.0,
        110.0,
        &[("d", n(0.02)), ("len", n(0.25)), ("end", ch("Closed (quarter-wave resonator)")), ("end_corr", n(0.0)), ("losses", Value::Param("loss".into()))],
    );
    let c4 = b.add("duct_chamber", "Chamber", 634.0, 110.0, &[("d_in", n(0.04)), ("d_c", n(0.12)), ("d_out", n(0.04)), ("len", n(0.3)), ("losses", Value::Param("loss".into()))]);
    let c5 = b.add("duct_pipe", "Outlet", 806.0, 110.0, &[("d", n(0.04)), ("len", n(0.3))]);
    let c6 = b.add("duct_end", "Termination", 978.0, 110.0, &[("end", ch("Anechoic"))]);
    b.con(c1, "out", c2, "in");
    b.con(c2, "out", c3, "in");
    b.con(c3, "out", c4, "in");
    b.con(c4, "out", c5, "in");
    b.con(c5, "out", c6, "in");
    b.p.cases.cases = ["Lossless", "Kirchhoff", "LNS"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "loss".into(),
        description: "".into(),
        options: vec!["None", "Kirchhoff (wide duct)", "LNS (narrow duct, Zwikker-Kosten / Stinson)"].into_iter().map(String::from).collect(),
        values: vec!["None", "Kirchhoff (wide duct)", "LNS (narrow duct, Zwikker-Kosten / Stinson)"].into_iter().map(String::from).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 100.0;
    s.f_max = 1200.0;
    s.n_freq = 2201;
    s.freq_log = false;
    s.gravity = [0.0; 3];
    b.p
}
