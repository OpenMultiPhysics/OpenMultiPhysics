#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// Built-in example models of the wave based method run through the Acoustics (WBM) analysis mode 'WBM example model', one per case.
/// Exact references: modal series of the cylinder (Morse and Ingard 1968) and sphere (Pierce 1989) scatterers, pulsating cylinder p = rho c v |H0(kr)/H1(ka)|.
pub fn build() -> Project {
    let mut b = B::new(
        "WBM example models - scattering and radiation benchmarks of the wave based method (cases)",
        "The Acoustics (WBM) component in mode 'WBM example model' solves one of the built-in models of the wave based method; the case parameter [example] picks it (15 of them: rigid, sound-soft and pulsating cylinder, rigid, sound-soft and pulsating sphere, anechoic duct, rigid square cylinder, two rigid cylinders, Helmholtz resonator scatterer, 3×3 sonic crystal, noise barrier with line source, bass-reflex loudspeaker, rigid cube and a monopole next to a rigid cube). The microphones are the probes of the chosen model. The analysis frequencies are set on the component in a Transient study (the study has no structure and runs for 0.01 s only): 4 logarithmically spaced frequencies from 100 to 1000 Hz (spacing 'Logarithmic': 100, 215.4, 464.2 and 1000 Hz). Exact references, written independently (modal series with Bessel / Hankel functions; SPL re 20 µPa, rms). Rigid cylinder (a = 0.5 m, 1 Pa plane wave, c = 340 m/s) at (-1, 0, 0): series 92.702 / 86.451 / 89.453 / 94.684 dB, run 92.702 / 86.451 / 89.453 / 94.684 dB. Sound-soft cylinder at (-1, 0, 0): series 93.761 / 94.174 / 94.321 / 84.851 dB, run 93.761 / 94.174 / 94.321 / 84.850 dB. Pulsating cylinder (a = 0.3 m, 1 mm/s, |p| = rho c v |H0(kr)/H1(ka)|) at (1, 0, 0): 75.851 / 77.321 / 77.909 / 78.080 dB in series and run. Rigid sphere (a = 0.5 m, Legendre series) at (-1, 0, 0): series 92.436 / 88.264 / 90.432 / 93.243 dB, run 92.436 / 88.264 / 90.431 / 93.244 dB; sound-soft sphere: series 92.739 / 92.842 / 93.054 / 87.742 dB, run 92.739 / 92.842 / 93.054 / 87.740 dB. Pulsating sphere (a = 0.2 m, 1 mm/s) at (1, 0, 0): |p| = rho c v ka/sqrt(1 + (ka)^2) a/r gives 60.181 / 65.271 / 68.112 / 69.075 dB, run identical. Anechoic duct: the travelling plane wave p = rho c v e^{-jkx} gives 83.361 dB at every frequency (run 83.361 dB). The other models have no closed form here; their run times are 0.4 s to about 4 s. The mode 'WBM model file (JSON)' reads a model file from a path (run it on the model file wbm/models/duct2d.json of the repository from the repository root); it is not part of this example because a stored model must not depend on a local path.",
    );
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        360.0,
        200.0,
        &[
            ("mode", ch("WBM example model")),
            ("example", Value::Param("example".into())),
            ("f_min", n(100.0)),
            ("f_max", n(1000.0)),
            ("n_freq", i(4)),
            ("spacing", ch("Logarithmic")),
            ("n_trunc", n(1.5)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    // without a 'mics' attribute the microphones are the probes of the chosen example
    if let Some(c) = b.p.comp_mut(ac) {
        c.params.remove("mics");
    }
    let rows: [(&str, &str); 15] = [
        ("Rigid cylinder", "Rigid cylinder (exact reference)"),
        (
            "Sound-soft cylinder",
            "Sound-soft cylinder (exact reference)",
        ),
        ("Pulsating cylinder", "Pulsating cylinder (exact reference)"),
        ("Rigid sphere", "Rigid sphere (exact reference)"),
        ("Sound-soft sphere", "Sound-soft sphere (exact reference)"),
        ("Pulsating sphere", "Pulsating sphere (exact reference)"),
        ("Anechoic duct", "Anechoic duct (exact reference)"),
        ("Rigid square cylinder", "Rigid square cylinder"),
        (
            "Two rigid cylinders",
            "Two rigid cylinders (multiple scattering)",
        ),
        ("Helmholtz resonator", "Helmholtz resonator scatterer"),
        ("Sonic crystal 3x3", "Sonic crystal (3×3 rod array)"),
        ("Noise barrier", "Noise barrier with line source"),
        ("Bass-reflex loudspeaker", "Bass-reflex loudspeaker"),
        ("Rigid cube", "Rigid cube"),
        ("Monopole by a cube", "Monopole next to a rigid cube"),
    ];
    b.p.cases.cases = rows
        .iter()
        .map(|r| Case {
            name: r.0.to_string(),
            active: true,
        })
        .collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "example".into(),
        description: "built-in WBM example model".into(),
        options: rows.iter().map(|r| r.1.to_string()).collect(),
        values: rows.iter().map(|r| r.1.to_string()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.01;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    b.p
}
