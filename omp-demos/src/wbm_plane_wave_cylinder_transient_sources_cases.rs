#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Rigid cylinder (radius 0.5 m, 2D) in a plane wave of 1 Pa at 500 Hz whose amplitude comes from a constant, a time function or a simulated velocity channel.
/// Exact modal series (Morse and Ingard 1968, sec. 8.2): p = sum eps_n i^n [J_n(kr) - J_n'(ka)/H_n'(ka) H_n(kr)] cos(n theta).
pub fn build() -> Project {
    let (f0, a0, mass) = (500.0, 1.0, 1.0);
    let mut b = B::new(
        "Plane wave on a rigid cylinder in a transient study - amplitude from a constant, a time history or a study channel (WBM, cases)",
        "A rigid circular cylinder of radius 0.5 m in an unbounded 2D fluid (rho = 1.225 kg/m^3, c = 340 m/s) is hit by a plane wave travelling in +x (Incident Plane Wave). The Acoustics (WBM) component works in a Transient study of 0.1 s: it Fourier-transforms the excitation at 4 logarithmically spaced frequencies from 125 to 1000 Hz (spacing 'Logarithmic', octaves, containing 500 Hz) with a Hann window. The case parameter [src] sets where the incident amplitude comes from: 'Constant amplitude' (1 Pa at every frequency), 'Time history (Fourier transform)' (a sine of 1 Pa at 500 Hz as a function of time) and 'Study output channel (Fourier transform)' (the 'Driver | velocity z' channel of a 1 kg point mass pushed by a sine force of m w = 3141.6 N at 500 Hz in the same run, used as a signal generator: its velocity amplitude F/(m w) = 1 is read as 1 Pa). Exact modal series for the rigid cylinder at 500 Hz: SPL (re 20 µPa, rms) 85.048 dB at (-1, 0) in front and 87.112 dB at (1, 0) behind it. Run: constant amplitude 85.048 / 87.114 dB; time history 85.037 / 87.103 dB (0.011 dB below the constant amplitude: the discrete Fourier sum of the sampled signal); study channel 84.976 / 87.042 dB (a further 0.06 dB from the first-order time integration of the driven mass).",
    );
    let dom = b.add(
        "ac_domain",
        "Fluid",
        380.0,
        230.0,
        &[
            ("adim", ch("2D")),
            ("region", ch("Unbounded (radiation / scattering)")),
            ("radius", n(0.0)),
            ("c", n(340.0)),
            ("rho", n(1.225)),
        ],
    );
    let cyl = b.add(
        "ac_obstacle",
        "Cylinder",
        140.0,
        230.0,
        &[("bc", ch("Rigid"))],
    );
    b.set_geom(cyl, circle_asset("Cylinder", [0.0, 0.0], 0.5));
    let wave = b.add(
        "ac_plane_wave",
        "Plane wave",
        140.0,
        100.0,
        &[
            ("dir", v3(1.0, 0.0, 0.0)),
            ("a_src", Value::Param("src".into())),
            ("amp", n(a0)),
            (
                "a_fn",
                f(FnSpec::Sine {
                    amp: a0,
                    freq: f0,
                    phase: 0.0,
                    offset: 0.0,
                }),
            ),
            ("a_ch", txt("Driver | velocity z")),
        ],
    );
    let mic = b.add(
        "ac_mic",
        "Microphones",
        380.0,
        100.0,
        &[
            ("layout", ch("Point list")),
            ("points", txt("-1 0 0; 1 0 0")),
        ],
    );
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        620.0,
        230.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(125.0)),
            ("f_max", n(1000.0)),
            ("n_freq", i(4)),
            ("spacing", ch("Logarithmic")),
            ("window", ch("Hann")),
            ("t_from", n(0.0)),
            ("n_trunc", n(1.5)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    for c in [cyl, wave, mic] {
        b.con(c, "domain", dom, "boundaries");
    }
    b.con(ac, "model", dom, "boundaries");
    // signal generator: a point mass pushed by a sine force, its velocity is the study output channel
    let driver = b.add(
        "body",
        "Driver",
        380.0,
        400.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(mass))],
    );
    let drive = b.add(
        "force",
        "Drive",
        140.0,
        400.0,
        &[
            (
                "dir",
                v3(0.0, 0.0, mass * 2.0 * std::f64::consts::PI * f0 * a0),
            ),
            (
                "fn",
                f(FnSpec::Sine {
                    amp: 1.0,
                    freq: f0,
                    phase: 0.0,
                    offset: 0.0,
                }),
            ),
        ],
    );
    b.con(drive, "to", driver, "frame");
    let opts = [
        "Constant amplitude",
        "Time history (Fourier transform)",
        "Study output channel (Fourier transform)",
    ];
    b.p.cases.cases = ["Constant", "Time history", "Study channel"]
        .iter()
        .map(|c| Case {
            name: c.to_string(),
            active: true,
        })
        .collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "src".into(),
        description: "source of the incident wave amplitude".into(),
        options: opts.iter().map(|s| s.to_string()).collect(),
        values: opts.iter().map(|s| s.to_string()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.1;
    s.dt = 1e-4;
    s.out_dt = 1e-4;
    b.p
}
