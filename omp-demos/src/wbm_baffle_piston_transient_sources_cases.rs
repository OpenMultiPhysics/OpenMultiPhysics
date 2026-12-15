#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A 1 m wide strip piston in an infinite rigid baffle (2D, y = 0) vibrating with 10 mm/s at 400 Hz; the velocity of the Acoustic Wall comes from a constant, a time function or a simulated velocity channel.
/// Exact Rayleigh integral for a line piston: p(x, y) = (w rho v / 2) integral H0^(2)(k sqrt((x - x')^2 + y^2)) dx'.
pub fn build() -> Project {
    let (f0, v0, mass) = (400.0, 1e-2, 1.0);
    let mut b = B::new(
        "Strip piston in a baffle in a transient study - wall velocity from a constant, a time history or a study channel (WBM, cases)",
        "A piston strip of width 1 m (x from -0.5 to 0.5 m) in an infinite rigid baffle (Acoustic Baffle at y = 0 with an Acoustic Wall 'Normal velocity (vibrating)' wired to it) radiates into the half plane above (2D Acoustic Fluid Domain, rho = 1.225 kg/m^3, c = 340 m/s). The Acoustics (WBM) component works in a Transient study of 0.1 s: it Fourier-transforms the excitation at 5 logarithmically spaced frequencies from 100 to 400 Hz (spacing 'Logarithmic', ratio sqrt 2, containing 400 Hz) with a Hann window. The case parameter [src] sets where the wall velocity amplitude comes from: 'Constant amplitude' (10 mm/s at every frequency), 'Time history (Fourier transform)' (a sine of 10 mm/s at 400 Hz as a function of time) and 'Study output channel (Fourier transform)' (the 'Driver | velocity z' channel of a 1 kg point mass pushed by a sine force of m w v0 = 25.13 N at 400 Hz in the same run: the velocity of the driven mass is the velocity of the piston). Exact check: the Rayleigh integral for a line piston in a rigid baffle, p = (w rho v/2) integral of H0^(2)(k R) dx' over the strip (evaluated with J0 and Y0 series), gives SPL (re 20 µPa, rms) 103.593 dB at (0, 1) and 84.538 dB at (1, 0.5) at 400 Hz. Run (truncation factor 3): constant amplitude 103.591 / 84.530 dB; time history 103.549 / 84.488 dB; study channel 103.545 / 84.484 dB (0.04 dB below the constant amplitude: the discrete Fourier sum of the sampled signal, 25 samples per period). At lower frequencies the wave based result of this strip deviates from the integral by up to 0.12 dB at (0, 1) and 0.3 dB at (1, 0.5) (100 Hz: 97.87 / 96.84 dB against 97.75 / 96.56 dB).",
    );
    let dom = b.add(
        "ac_domain",
        "Fluid",
        380.0,
        230.0,
        &[
            ("adim", ch("2D")),
            ("region", ch("Unbounded (radiation / scattering)")),
            ("radius", n(0.6)),
            ("c", n(340.0)),
            ("rho", n(1.225)),
        ],
    );
    let baffle = b.add(
        "ac_baffle",
        "Rigid baffle",
        380.0,
        120.0,
        &[("offset", n(0.0))],
    );
    let wall = b.add(
        "ac_wall",
        "Piston",
        140.0,
        120.0,
        &[
            ("s0", n(-0.5)),
            ("s1", n(0.5)),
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
    let mic = b.add(
        "ac_mic",
        "Microphones",
        140.0,
        280.0,
        &[
            ("layout", ch("Point list")),
            ("points", txt("0 1 0; 1 0.5 0")),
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
            ("n_trunc", n(3.0)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    b.con(baffle, "domain", dom, "boundaries");
    b.con(wall, "domain", baffle, "walls");
    b.con(mic, "domain", dom, "boundaries");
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
        420.0,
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
        description: "source of the wall velocity amplitude".into(),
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
