//! Loudspeaker in an infinite baffle, amplifier -> voice coil -> cone (Chrono shaft and body) -> WBM
//! radiation: the on-axis SPL at 1 m for 1 W into R_e at 300 Hz (mass-controlled band, ka ≈ 0.36)
//! against:
//! 1. Exact steady-state electro-mechanical cone velocity u_exact = |V_peak / (Z_e Z_m / Bl + Bl)| = 0.12815 m/s
//!    and baffled small-piston radiation p_rms = rho * f * S_d * u / (sqrt(2) * r) -> 86.690 dB SPL
//!    (Kinsler et al., *Fundamentals of Acoustics*).
//! 2. Thiele-Small reference efficiency eta_0 = (4 pi^2 / c^3) * f_s^3 * V_as / Q_es -> 86.599 dB SPL
//!    (Thiele 1971; Small 1972; differs by 0.091 dB from the full electro-mechanical model at 300 Hz due
//!    to finite L_e, K_ms, and R_ms).
//! One-way coupling: the radiation load does not act back on the cone.

use crate::common::*;
use num_complex::Complex64 as C;

#[test]
fn loudspeaker_radiated_spl() {
    let (re, le, bl, mms, kms, rms, sd, rho, c) =
        (5.6f64, 0.6e-3f64, 7.4f64, 0.0185f64, 1540.0f64, 1.1f64, 0.0132f64, 1.204f64, 343.0f64);
    let res = run(&demo_id("el_loudspeaker_radiation"), 0);
    let spl = res.spectra.iter().find(|s| s.comp == "Radiation" && s.name == "SPL at (1, 0, 0)").unwrap_or_else(|| {
        panic!("spectra: {:?}", res.spectra.iter().map(|s| format!("{}|{}", s.comp, s.name)).collect::<Vec<_>>())
    });
    let k = spl.freq.iter().position(|f| (*f - 300.0).abs() < 1e-6).expect("300 Hz line");
    let got = spl.data[k];
    // Simulated cone velocity amplitude over the last whole periods vs exact electro-mechanical steady state
    // (tolerance 2%: Euler implicit dt = 20 us at 300 Hz plus discrete out_dt = 100 us peak sampling ~0.44%)
    let w = std::f64::consts::TAU * 300.0;
    let v_peak = (2.0 * re).sqrt();
    let ze = C::new(re, w * le);
    let zm = C::new(rms, w * mms - kms / w);
    let u_exact = (C::new(v_peak, 0.0) / (ze * zm / bl + bl)).norm();
    let u = channel(&res, "Woofer", "velocity");
    let k0 = res.time.iter().position(|t| *t >= 0.15).unwrap();
    let u_amp = u[k0..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(rel(u_amp, u_exact) < 0.02, "cone velocity amplitude {u_amp:.5} m/s vs exact {u_exact:.5} m/s");
    // Baffled small piston from exact analytical velocity (independent of simulated u_amp) and from u_amp:
    // 0.2 dB accounts for time-stepping amplitude attenuation (~0.08 dB) and weak scattering off the 2 cm dummy sphere (ka ~ 0.11)
    let spl_piston_exact = 20.0 * (rho * 300.0 * sd * u_exact / 2f64.sqrt() / 2e-5).log10();
    assert!(
        (got - spl_piston_exact).abs() < 0.2,
        "SPL {got:.3} dB vs exact baffled piston {spl_piston_exact:.3} dB (limit 0.2 dB)"
    );
    let spl_piston_sim = 20.0 * (rho * 300.0 * sd * u_amp / 2f64.sqrt() / 2e-5).log10();
    assert!(
        (got - spl_piston_sim).abs() < 0.2,
        "SPL {got:.3} dB vs baffled piston (sim u) {spl_piston_sim:.3} dB (limit 0.2 dB)"
    );
    // Thiele-Small mass-controlled sensitivity (theoretical offset +0.091 dB at 300 Hz from finite Le, Kms, Rms)
    let fs = (kms / mms).sqrt() / std::f64::consts::TAU;
    let vas = rho * c * c * sd * sd / kms;
    let qes = std::f64::consts::TAU * fs * mms * re / (bl * bl);
    let eta0 = 4.0 * std::f64::consts::PI.powi(2) / c.powi(3) * fs.powi(3) * vas / qes;
    let spl_ts = 10.0 * (rho * c * eta0 / (2.0 * std::f64::consts::PI) / 4e-10).log10();
    assert!((got - spl_ts).abs() < 0.25, "SPL {got:.3} dB vs Thiele-Small sensitivity {spl_ts:.3} dB (limit 0.25 dB)");
    // Neighbouring analysis lines carry (almost) nothing: the tone sits on the 300 Hz bin
    assert!(spl.data[k] - spl.data[k - 1] > 20.0);
}
