#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A 0.5 m conical area change from a 1 mm to a 2 mm tube with anechoic ends; the loss model of the transition is the case parameter.
/// Gentle taper (WKB): extra TL = 8.686 · integral of Im(k(r(x))) dx; Kirchhoff: 8.686 · B · L · ln(r2/r1)/(r2 - r1) with alpha = B/r.
pub fn build() -> Project {
    let mut b = B::new(
        "Conical area change in a narrow duct - Kirchhoff and LNS losses of the transition (cases)",
        "A conical Duct Area Change (24-step staircase) of 0.5 m length from a 1 mm to a 2 mm diameter tube between a Duct Source and an anechoic termination, air at 20 °C, Frequency study 250-3000 Hz. The loss model of the transition is the case parameter: lossless, Kirchhoff (wide-duct boundary layer) or LNS (Zwikker-Kosten / Stinson, exact for narrow tubes). The lossless case shows the reflection of the area change alone (TL 0.30 dB at 250 Hz, below 0.02 dB above 750 Hz). For a gentle taper the extra loss is the integral of the local attenuation along the duct, delta TL = 8.686 · integral of Im k(r(x)) dx, with r(x) the local radius; for the Kirchhoff attenuation alpha = B/r (B = (1/c) sqrt(nu w/2)(1 + (gamma - 1)/sqrt(Pr))) it is 8.686 · B · L · ln(r2/r1)/(r2 - r1). Checks (loss minus lossless TL against the integral, evaluated with the Bessel-function LNS wavenumber for the LNS case): Kirchhoff 2.77 / 3.98 / 5.66 / 9.76 dB at 250 / 500 / 1000 / 3000 Hz against 2.82 / 3.98 / 5.63 / 9.75 dB; LNS 3.22 / 4.41 / 5.34 / 6.08 dB at 250 / 500 / 750 / 1000 Hz against 3.27 / 4.42 / 5.31 / 6.06 dB (agreement within 2 %, the staircase and the weak reflections being the difference). The tube radius (0.5-1 mm) is of the order of the viscous boundary layer below 1 kHz, so LNS adds about 0.43 dB to the wide-duct Kirchhoff loss (16 % at 250 Hz, 7 % at 1 kHz, 4 % at 3 kHz).",
    );
    let src = b.add("duct_source", "Source", 100.0, 110.0, &[("T", n(293.15))]);
    let taper = b.add(
        "duct_transition",
        "Taper",
        320.0,
        110.0,
        &[
            ("d1", n(0.001)),
            ("d2", n(0.002)),
            ("len", n(0.5)),
            ("losses", Value::Param("loss".into())),
        ],
    );
    let end = b.add(
        "duct_end",
        "Termination",
        540.0,
        110.0,
        &[("end", ch("Anechoic"))],
    );
    b.con(src, "out", taper, "in");
    b.con(taper, "out", end, "in");
    let opts = [
        "None",
        "Kirchhoff (wide duct)",
        "LNS (narrow duct, Zwikker-Kosten / Stinson)",
    ];
    b.p.cases.cases = ["Lossless", "Kirchhoff", "LNS"]
        .iter()
        .map(|c| Case {
            name: c.to_string(),
            active: true,
        })
        .collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "loss".into(),
        description: "wall loss model of the area change".into(),
        options: opts.iter().map(|s| s.to_string()).collect(),
        values: opts.iter().map(|s| s.to_string()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 250.0;
    s.f_max = 3000.0;
    s.n_freq = 12;
    s.freq_log = false;
    b.p
}
