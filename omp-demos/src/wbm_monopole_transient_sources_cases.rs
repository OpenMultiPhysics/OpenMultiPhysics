#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Monopole of volume velocity 1e-3 m^3/s at 200 Hz in free space whose strength comes from a constant, a time function or a simulated velocity channel.
/// Free-field monopole: |p| = w rho Q / (4 pi r).
pub fn build() -> Project {
    let (f0, q0, mass) = (200.0, 1e-3, 1.0);
    let mut b = B::new(
        "Point source in a transient study - strength from a constant, a time history or a study channel (WBM, cases)",
        "A monopole (Acoustic Point Source, 'Volume velocity (m³/s)') of strength Q = 1e-3 m³/s at 200 Hz radiates into free space (3D Acoustic Fluid Domain, rho = 1.225 kg/m^3, c = 340 m/s; a 2 cm rigid ball 0.5 m aside is only there because the 3D exterior model needs an obstacle, its scattering is below 0.1 %). The Acoustics (WBM) component works in a Transient study of 0.1 s: it Fourier-transforms the excitation at 5 logarithmically spaced frequencies from 100 to 400 Hz (spacing 'Logarithmic', ratio sqrt 2, containing 200 Hz) with a Hann window. The case parameter [src] sets where the strength comes from: 'Constant amplitude' (1e-3 m³/s at every frequency), 'Time history (Fourier transform)' (a sine of 1e-3 m³/s at 200 Hz as a function of time) and 'Study output channel (Fourier transform)' (the 'Driver | velocity z' channel of a 1 kg point mass pushed by a sine force of m w Q = 1.2566 N at 200 Hz in the same run, used as a signal generator: its velocity amplitude 1e-3 is read as 1e-3 m³/s). Free-field monopole |p| = w rho Q/(4 pi r): SPL (re 20 µPa, rms) at (1, 0, 0) and (0, 0, 2) is 72.732 dB and 66.711 dB at 200 Hz, falling 6.02 dB per distance doubling. Run: constant amplitude 72.733 / 66.712 dB; time history 72.722 / 66.701 dB; study channel 72.721 / 66.700 dB (0.011 dB below the constant amplitude: the discrete Fourier sum of the sampled signal). In the constant case the level rises 6.02 dB per octave (w rho Q/(4 pi r)): 66.711 dB at 100 Hz, 78.752 dB at 400 Hz at (1, 0, 0).",
    );
    let dom = b.add(
        "ac_domain",
        "Fluid",
        380.0,
        230.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded (radiation / scattering)")),
            ("radius", n(0.0)),
            ("c", n(340.0)),
            ("rho", n(1.225)),
        ],
    );
    let ball = b.add(
        "ac_obstacle",
        "Probe ball",
        140.0,
        340.0,
        &[("bc", ch("Rigid"))],
    );
    b.set_geom(ball, sphere_asset("Probe ball", [0.0, -0.5, 0.0], 0.02));
    let src = b.add(
        "ac_source",
        "Monopole",
        140.0,
        120.0,
        &[
            ("pos", v3(0.0, 0.0, 0.0)),
            ("skind", ch("Volume velocity (m³/s)")),
            ("s_src", Value::Param("src".into())),
            ("strength", n(q0)),
            (
                "s_fn",
                f(FnSpec::Sine {
                    amp: q0,
                    freq: f0,
                    phase: 0.0,
                    offset: 0.0,
                }),
            ),
            ("s_ch", txt("Driver | velocity z")),
        ],
    );
    let mic = b.add(
        "ac_mic",
        "Microphones",
        380.0,
        100.0,
        &[
            ("layout", ch("Point list")),
            ("points", txt("1 0 0; 0 0 2")),
        ],
    );
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        620.0,
        230.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(100.0)),
            ("f_max", n(400.0)),
            ("n_freq", i(5)),
            ("spacing", ch("Logarithmic")),
            ("window", ch("Hann")),
            ("t_from", n(0.0)),
            ("n_trunc", n(1.5)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    for c in [ball, src, mic] {
        b.con(c, "domain", dom, "boundaries");
    }
    b.con(ac, "model", dom, "boundaries");
    // signal generator: a point mass pushed by a sine force, its velocity is the study output channel
    let driver = b.add(
        "body",
        "Driver",
        380.0,
        420.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(mass))],
    );
    let drive = b.add(
        "force",
        "Drive",
        140.0,
        460.0,
        &[
            (
                "dir",
                v3(0.0, 0.0, mass * 2.0 * std::f64::consts::PI * f0 * q0),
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
        description: "source of the monopole strength".into(),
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
