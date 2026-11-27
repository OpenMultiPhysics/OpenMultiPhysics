//! Loudspeaker in an infinite baffle, amplifier → voice coil → cone (Chrono shaft and body) → WBM
//! radiation: the on-axis SPL at 1 m for 1 W into R_e at 300 Hz (mass-controlled band, ka ≈ 0.36)
//! against the baffled small piston p = ρ·f·U/r (U from the simulated cone velocity) and against the
//! Thiele–Small reference efficiency η0 = (4π²/c³)·f_s³·V_as/Q_es (SPL = 10·log10(ρc·η0·1 W/(2π·r²)/p_ref²)).
//! One-way coupling: the radiation load does not act back on the cone.

mod common;
use common::*;

#[test]
fn loudspeaker_radiated_spl() {
    let (re, bl, mms, kms, sd, rho, c) = (5.6f64, 7.4f64, 0.0185f64, 1540.0f64, 0.0132f64, 1.204f64, 343.0f64);
    let res = run(&demo_id("el_loudspeaker_radiation"), 0);
    let spl = res.spectra.iter().find(|s| s.comp == "Radiation" && s.name == "SPL at (1, 0, 0)").unwrap_or_else(|| panic!("spectra: {:?}", res.spectra.iter().map(|s| format!("{}|{}", s.comp, s.name)).collect::<Vec<_>>()));
    let k = spl.freq.iter().position(|f| (*f - 300.0).abs() < 1e-6).expect("300 Hz line");
    let got = spl.data[k];
    // simulated cone velocity amplitude over the last whole periods
    let u = channel(&res, "Woofer", "velocity");
    let k0 = res.time.iter().position(|t| *t >= 0.15).unwrap();
    let u_amp = u[k0..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let p_rms = rho * 300.0 * sd * u_amp / 2f64.sqrt();
    let spl_piston = 20.0 * (p_rms / 2e-5).log10();
    assert!((got - spl_piston).abs() < 1.5, "SPL {got} dB vs baffled piston {spl_piston} dB");
    // Thiele–Small sensitivity
    let fs = (kms / mms).sqrt() / std::f64::consts::TAU;
    let vas = rho * c * c * sd * sd / kms;
    let qes = std::f64::consts::TAU * fs * mms * re / (bl * bl);
    let eta0 = 4.0 * std::f64::consts::PI.powi(2) / c.powi(3) * fs.powi(3) * vas / qes;
    let spl_ts = 10.0 * (rho * c * eta0 / (2.0 * std::f64::consts::PI) / 4e-10).log10();
    assert!((got - spl_ts).abs() < 1.5, "SPL {got} dB vs Thiele–Small sensitivity {spl_ts} dB");
    // neighbouring analysis lines carry (almost) nothing: the tone sits on the 300 Hz bin
    assert!(spl.data[k] - spl.data[k - 1] > 20.0);
}
