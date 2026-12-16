//! Acoustics (WBM) on a transient run: the run log warns when the output interval is longer than 1/(2·f_max).
//!
//! A rigid sphere (r = 0.1 m) shaken by a force radiates; the analysis Fourier transforms the output samples at
//! 50–400 Hz. The Nyquist limit for f_max = 400 Hz is 1/(2·400) = 1.25 ms: an output interval of 10 ms aliases the
//! vibration spectrum and must be reported (the message names the largest sensible interval, 0.0013 s); 1 ms (steps
//! of 1 ms) does not. Without the warning the radiated levels are silently wrong.

use crate::common::*;

fn log_of(out_dt: f64) -> Vec<String> {
    let mut b = B::new("sphere", "");
    let s = b.add("body", "Ball", 200.0, 100.0, &[("density", n(1000.0))]);
    b.set_geom(s, sphere_asset("Ball", [0.0; 3], 0.1));
    let fo = b.add("force", "Shaker", 50.0, 100.0, &[("dir", v3(0.0, 0.0, 10.0))]);
    b.con(fo, "to", s, "frame");
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        400.0,
        100.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("mics", Value::Text("0 0 1".into())),
            ("h", n(0.03)),
            ("patches", i(4)),
            ("c", n(343.0)),
            ("rho", n(1.21)),
            ("store_fields", Value::Bool(false)),
            ("f_min", n(50.0)),
            ("f_max", n(400.0)),
            ("n_freq", i(3)),
        ],
    );
    b.con(ac, "body", s, "frame");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.2;
    p.study.dt = 0.001;
    p.study.out_dt = out_dt;
    run(&p, 0).log
}

#[test]
fn coarse_output_interval_warns_about_aliasing() {
    let coarse = log_of(0.01);
    assert!(coarse.iter().any(|l| l.contains("alias")), "no aliasing warning for out_dt = 10 ms: {coarse:?}");
    let fine = log_of(0.001);
    assert!(!fine.iter().any(|l| l.contains("alias")), "spurious aliasing warning for out_dt = 1 ms: {fine:?}");
}
