//! Rigid-body radiation (Acoustics WBM): the near-field core box follows the orientation of the body.
//!
//! A 0.4 × 0.06 × 0.06 m rigid box (ρ = 1000 kg/m³) is shaken along its long axis by a 10 N force and radiates to a
//! microphone 1 m away on that axis (frequency sweep, 200 and 400 Hz). The same bar turned by 90° about z, force and
//! microphone turned with it (world axes x → y), is the same physical problem, so the sound pressure level at the
//! microphone and the sound power level must agree. The extents of the core box around the body were computed
//! from the unrotated shape, so for the turned bar (long side along y) the box was 0.2 m wide in x and 0.03 m in y
//! and the body stuck out of it; they now come from the world-space vertices of the body surface.
//! Tolerance 0.05 dB: the two problems are mirror images on the same mesh rules (a 45° bar is not used, its surface
//! mesh differs by several dB at this coarse resolution: the equivalence is exact only for the quarter turn).

use crate::common::*;

fn levels(rot_z: f64, force: [f64; 3], mic: &str) -> (Vec<f64>, Vec<f64>) {
    let mut b = B::new("bar", "");
    let bar = b.add("body", "Bar", 200.0, 100.0, &[("density", n(1000.0)), ("rot", v3(0.0, 0.0, rot_z))]);
    b.set_geom(bar, box_asset("Bar", [0.0; 3], [0.4, 0.06, 0.06], [0.0; 3]));
    let fo = b.add("force", "Shaker", 50.0, 100.0, &[("dir", v3(force[0], force[1], force[2]))]);
    b.con(fo, "to", bar, "frame");
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        400.0,
        100.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("mics", Value::Text(mic.into())),
            ("h", n(0.03)),
            ("patches", i(4)),
            ("c", n(343.0)),
            ("rho", n(1.21)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    b.con(ac, "body", bar, "frame");
    let mut p = b.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 200.0;
    p.study.f_max = 400.0;
    p.study.n_freq = 2;
    let r = run(&p, 0);
    let spl = r.spectra.iter().find(|s| s.name.starts_with("SPL at (")).expect("SPL spectrum").data.clone();
    let swl =
        r.spectra.iter().find(|s| s.name == "sound power level").expect("sound power level spectrum").data.clone();
    (spl, swl)
}

#[test]
fn quarter_turned_bar_radiates_the_same() {
    let (spl0, swl0) = levels(0.0, [10.0, 0.0, 0.0], "1 0 0");
    let (spl90, swl90) = levels(90.0, [0.0, 10.0, 0.0], "0 1 0");
    for k in 0..2 {
        assert!(spl0[k] > 20.0, "bar along x radiates nothing on its axis: {} dB", spl0[k]);
        assert!(
            (spl0[k] - spl90[k]).abs() < 0.05,
            "frequency {k}: SPL {} dB (along x) vs {} dB (turned to y)",
            spl0[k],
            spl90[k]
        );
        assert!(
            (swl0[k] - swl90[k]).abs() < 0.05,
            "frequency {k}: sound power level {} dB vs {} dB",
            swl0[k],
            swl90[k]
        );
    }
}
