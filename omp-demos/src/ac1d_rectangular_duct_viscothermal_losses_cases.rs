#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A 5 m rectangular duct (50 mm × 20 mm) with anechoic ends; the wall loss model is the case parameter (none, Kirchhoff, LNS).
/// Kirchhoff: TL = 8.686 · alpha · L with alpha = (1/(r_h c)) sqrt(nu w / 2) (1 + (gamma - 1)/sqrt(Pr)) and r_h = 2A/P.
pub fn build() -> Project {
    let mut b = B::new(
        "Rectangular duct thermoviscous losses - lossless, Kirchhoff and LNS (cases)",
        "A 5 m long rectangular duct of 50 mm × 20 mm cross-section (Duct element with shape 'Rectangular') between a Duct Source and an anechoic termination, air at 20 °C, Frequency study 250-3000 Hz (below the first cross mode, c/(2 × 50 mm) = 3.4 kHz). The wall loss model of the duct is the case parameter: lossless, the Kirchhoff boundary-layer attenuation of a wide duct, and the low-reduced-frequency linearized Navier-Stokes model (Zwikker-Kosten / Stinson, which uses the hydraulic radius r_h = 2A/P = 14.3 mm for a rectangle). With matched ends the transmission loss is the attenuation of the wave: TL = 8.686 · alpha · L, with the Kirchhoff constant alpha = (1/(r_h c)) sqrt(nu w/2) (1 + (gamma - 1)/sqrt(Pr)) (Kirchhoff 1868; Stinson 1991). Checks: lossless TL = 0 dB; Kirchhoff TL = 1.422 / 2.010 / 2.843 / 4.021 / 4.924 dB at 250 / 500 / 1000 / 2000 / 3000 Hz, equal to the closed form to four digits (1.422 / 2.010 / 2.843 / 4.021 / 4.924); LNS adds a nearly constant 0.010 dB (1.432 / 2.020 / 2.853 / 4.031 / 4.934 dB), the O(1/lambda_v) correction of the wide-duct limit, since the boundary layer (0.1 mm) is thin against the 14 mm hydraulic radius.",
    );
    let src = b.add("duct_source", "Source", 100.0, 110.0, &[("T", n(293.15))]);
    let duct = b.add(
        "duct_pipe",
        "Duct",
        320.0,
        110.0,
        &[
            ("shape", ch("Rectangular")),
            ("w", n(0.05)),
            ("h", n(0.02)),
            ("len", n(5.0)),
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
    b.con(src, "out", duct, "in");
    b.con(duct, "out", end, "in");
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
        description: "wall loss model of the duct".into(),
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
