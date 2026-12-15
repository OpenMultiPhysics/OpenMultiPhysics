#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Closed–closed organ pipe: Hann-windowed 3-cycle sine burst at the fundamental from an Acoustic Source, free ringing afterwards.
pub fn build() -> Project {
    let (len, t0) = (1.0_f64, 293.15_f64);
    // speed of sound of air at t0 (γ = 1.4, R = 287 J/(kg·K)) sets the burst frequency
    let c = (1.4_f64 * 287.0 * t0).sqrt();
    let f0 = c / (2.0 * len);
    let (cycles, np) = (3.0_f64, 90usize);
    let tb = cycles / f0;
    let mut pts: Vec<[f64; 2]> = (0..=np)
        .map(|k| {
            let t = tb * k as f64 / np as f64;
            let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * t / tb).cos());
            [t, 0.001 * w * (2.0 * std::f64::consts::PI * f0 * t).sin()]
        })
        .collect();
    pts.push([tb * 1.0001, 0.0]);
    pts.push([1.0, 0.0]);
    let mut b = B::new(
        "Closed tube acoustic resonance (organ pipe)",
        "Acoustics check: a 1 m air pipe closed at both ends (100 cells, 20 °C, frictionless) is excited at end a by an Acoustic Source: a Hann-windowed 3-cycle sine burst of volume velocity at the nominal fundamental, after which the air column rings freely. The pressure probes show standing waves of the closed–closed pipe, whose resonances are f_n = n·c/(2L) (L = 1 m, c ≈ 343 m/s: f_1 ≈ 172 Hz, period 2L/c ≈ 5.8 ms). Open the FFT view of 'pressure @ 0.3 m' to see the fundamental; the probe at 0.5 m sits in the pressure node of the fundamental (it only sees the weak 2nd harmonic).",
    );
    let pipe = b.add("gas_pipe", "Pipe", 300.0, 100.0, &[("length", n(len)), ("d_a", n(0.05)), ("d_b", n(0.05)), ("ncells", i(100)), ("friction", ch("Frictionless")), ("p0", n(101325.0)), ("T0", n(t0)), ("probes", Value::Text("0.3, 0.5".into()))]);
    let src = b.add("gas_source", "Speaker", 100.0, 100.0, &[("q", f(FnSpec::Table { pts }))]);
    b.con(src, "node", pipe, "a");
    b.add("gas_setup", "GasSetup", 200.0, 260.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.1;
    s.dt = 5e-5;
    s.out_dt = 5e-5;
    b.p
}
