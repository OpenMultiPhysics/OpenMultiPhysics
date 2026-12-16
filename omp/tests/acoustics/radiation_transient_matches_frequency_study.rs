//! Acoustics (WBM) radiation of a connected rigid body, Transient study against Frequency study: a free 0.2 m cube (ρ = 1000 kg/m³, 8 kg) shaken
//! by the force F(t) = 10 N sin(2π·200 Hz·t) along z radiates the same sound level at the forcing frequency whichever study computes it.
//!
//! Frequency study: the body velocity amplitude is v = F/(m ω) at each line of the sweep (100, 200, 300 Hz) and the component radiates it.
//! Transient study: the body starts at rest, so its velocity is v(t) = F/(m ω) (1 − cos ωt), a harmonic part plus a constant offset that the
//! Fourier transform removes (mean subtracted); the run lasts 0.5 s and the transform covers 0.1 … 0.5 s, 80 whole periods of 5 ms
//! (`t_from`, rectangular window), sampled every 0.1 ms (50 points per period). The component Fourier transforms the vibration at the same three
//! sweep lines; only the line at 200 Hz carries a force, and its SPL (re 20 µPa, rms) at the microphones (0, 0, 1) and (0.6, 0, 0.8) m
//! must agree with the Frequency study to 0.5 dB (6 % of the pressure; the transient run adds only the sampling of the Fourier sum, the rigid body
//! has no resonance and no settling, so the expected difference is far smaller).

use crate::common::*;

fn model(transient: bool) -> Project {
    let (a, rho) = (0.2f64, 1000.0f64);
    let mut bld = B::new("radiator", "");
    let id = bld.add("body", "Box", 200.0, 100.0, &[("density", n(rho))]);
    bld.set_geom(id, box_asset("Box", [0.0; 3], [a, a, a], [0.0; 3]));
    let shaker = bld.add(
        "force",
        "Shaker",
        50.0,
        100.0,
        &[("dir", v3(0.0, 0.0, 10.0)), ("fn", f(FnSpec::Sine { amp: 1.0, freq: 200.0, phase: 0.0, offset: 0.0 }))],
    );
    bld.con(shaker, "to", id, "frame");
    let ac = bld.add(
        "wbm_acoustics",
        "Acoustics",
        400.0,
        100.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("mics", Value::Text("0 0 1; 0.6 0 0.8".into())),
            ("h", n(0.04)),
            ("patches", i(2)),
            ("store_fields", Value::Bool(false)),
            ("f_min", n(100.0)),
            ("f_max", n(300.0)),
            ("n_freq", i(3)),
            ("t_from", n(0.1)),
        ],
    );
    bld.con(ac, "body", id, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    if transient {
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 0.5;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-4;
    } else {
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 100.0;
        p.study.f_max = 300.0;
        p.study.n_freq = 3;
    }
    p
}

#[test]
fn transient_radiation_matches_the_frequency_study_at_the_forcing_frequency() {
    let rf = run(&model(false), 0);
    let rt = run(&model(true), 0);
    let spl = |r: &CaseResult, mic: &str| {
        r.spectra
            .iter()
            .find(|s| s.name == format!("SPL at ({mic})"))
            .unwrap_or_else(|| panic!("{:?}", r.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>()))
            .clone()
    };
    for mic in ["0, 0, 1", "0.6, 0, 0.8"] {
        let (sf, st) = (spl(&rf, mic), spl(&rt, mic));
        assert_eq!(sf.freq.len(), 3, "three sweep lines");
        assert_eq!(st.freq.len(), 3, "three transient lines");
        assert!(
            (sf.freq[1] - 200.0).abs() < 1e-6 && (st.freq[1] - 200.0).abs() < 1e-6,
            "forcing line at 200 Hz: {:?} / {:?}",
            sf.freq,
            st.freq
        );
        let (x, y) = (sf.data[1], st.data[1]);
        assert!(x.is_finite() && y.is_finite() && x > 20.0, "mic ({mic}): frequency study {x} dB, transient {y} dB");
        assert!((x - y).abs() <= 0.5, "mic ({mic}): frequency study {x} dB vs transient study {y} dB at 200 Hz");
    }
}
