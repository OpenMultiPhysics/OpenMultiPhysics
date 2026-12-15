#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Pulsating sphere (radius 0.2 m, surface velocity 1 mm/s at 200 Hz) whose normal velocity comes from a constant amplitude, a time function or the velocity
/// channel of a simulated mass. Exact monopole field: |p| = rho c v (ka/sqrt(1 + (ka)^2)) (a/r).
pub fn build() -> Project {
    let (f0, v0, mass) = (200.0, 1e-3, 1.0);
    let mut b = B::new(
        "Pulsating sphere in a transient study - velocity amplitude from a constant, a time history or a study channel (WBM, cases)",
        "A sphere of radius 0.2 m with a vibrating surface (Acoustic Obstacle, 'Normal velocity (vibrating)') radiates into free space (3D Acoustic Fluid Domain, rho = 1.225 kg/m^3, c = 340 m/s). The Acoustics (WBM) component works in a Transient study of 0.1 s: it Fourier-transforms the excitation at 5 logarithmically spaced frequencies from 100 to 400 Hz (spacing 'Logarithmic', ratio sqrt 2, containing 200 Hz) with a Hann window. The case parameter [src] sets where the amplitude of the surface velocity comes from: 'Constant amplitude' (1 mm/s at every frequency), 'Time history (Fourier transform)' (a sine of 1 mm/s amplitude at 200 Hz given as a function of time) and 'Study output channel (Fourier transform)' (the 'Driver | velocity z' channel of a 1 kg point mass pushed by a sine force of m w v0 = 1.2566 N at 200 Hz in the same run; its velocity (1 - cos) amplitude is F/(m w) = 1 mm/s, the mean is removed by the transform). Exact check (monopole of a pulsating sphere, |p| = rho c v ka/sqrt(1 + (ka)^2) · a/r, ka = 0.739): SPL (re 20 µPa, rms) at (1, 0, 0) and (0, 0, 2) is 64.864 dB and 58.843 dB at 200 Hz. Run: constant amplitude 64.864 / 58.843 dB; time history 64.853 / 58.833 dB; study channel 64.853 / 58.832 dB (0.011 dB, 0.13 %, below the constant amplitude: the discrete Fourier sum of the sampled signal). Frequencies where the signal has no line (141 and 283 Hz) show only leakage, more than 60 dB below the 200 Hz level.",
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
    let sph = b.add(
        "ac_obstacle",
        "Pulsating sphere",
        140.0,
        230.0,
        &[
            ("bc", ch("Normal velocity (vibrating)")),
            ("vn_src", Value::Param("src".into())),
            ("vn", n(v0)),
            (
                "vn_fn",
                f(FnSpec::Sine {
                    amp: v0,
                    freq: f0,
                    phase: 0.0,
                    offset: 0.0,
                }),
            ),
            ("vn_ch", txt("Driver | velocity z")),
        ],
    );
    b.set_geom(sph, sphere_asset("Pulsating sphere", [0.0; 3], 0.2));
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
    for c in [sph, mic] {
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
                v3(0.0, 0.0, mass * 2.0 * std::f64::consts::PI * f0 * v0),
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
        description: "source of the surface velocity amplitude".into(),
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
