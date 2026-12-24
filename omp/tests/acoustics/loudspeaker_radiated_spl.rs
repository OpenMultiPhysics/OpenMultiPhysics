//! Loudspeaker in a closed cabinet, amplifier -> voice coil -> cone (Chrono shaft and body) -> hybrid FE / wave based
//! radiation: the on-axis SPL at 1 m for 1 W into R_e at 300 Hz (mass-controlled band, ka = 0.356 for the cone radius
//! a = 64.8 mm) against:
//! 1. Exact steady-state electro-mechanical cone velocity with the radiation load of a baffled circular piston,
//!    u = |V_peak / (Z_e Z_m / Bl + Bl)|, Z_m = R_ms + j(w M_ms - K_ms / w) + Z_r, with the exact piston impedance
//!    Z_r = rho c S (1 - 2 J1(2ka) / (2ka) + j 2 H1(2ka) / (2ka)) (Kinsler et al., *Fundamentals of Acoustics*,
//!    radiation impedance of a baffled piston; H1 the Struve function): R_r = 0.338 N s/m, M_r = 0.84 g.
//!    K_ms is the suspension (1540 N/m) plus the air spring of the closed cabinet (2470 N/m), so u = 0.12675 m/s
//!    (0.13304 m/s without the air load).
//! 2. The radiated SPL of the cabinet lies between the free-space monopole of the cone's volume velocity
//!    Q = S_d u, p = rho w Q / (4 pi r) (80.6 dB at 1 m), and the infinite-baffle half-space value p = rho f Q / r
//!    (86.6 dB): the 0.22 x 0.24 x 0.30 m cabinet is in its baffle-step transition at 300 Hz (corner about
//!    c / (pi W) = 400 Hz for the 0.27 m front). A margin of 0.5 dB covers the finite-size directivity.

use crate::common::*;
use num_complex::Complex64 as C;

/// Bessel function J1 by its power series (converges quickly for the argument 0.7 of this test).
fn bessel_j1(x: f64) -> f64 {
    let (mut term, mut sum) = (x / 2.0, x / 2.0);
    for m in 1..30 {
        term *= -(x / 2.0) * (x / 2.0) / (m as f64 * (m as f64 + 1.0));
        sum += term;
    }
    sum
}

/// Struve function H1 by its power series, H1(x) = sum (-1)^m (x/2)^(2m+2) / (Gamma(m + 3/2) Gamma(m + 5/2)).
fn struve_h1(x: f64) -> f64 {
    // Gamma(3/2) = sqrt(pi) / 2, Gamma(5/2) = 3 sqrt(pi) / 4, and Gamma(m + 3/2 + 1) = (m + 3/2) Gamma(m + 3/2)
    let (g1, g2) = (std::f64::consts::PI.sqrt() / 2.0, 3.0 * std::f64::consts::PI.sqrt() / 4.0);
    let (mut gm1, mut gm2, mut sum) = (g1, g2, 0.0);
    let h = x / 2.0;
    let mut pw = h * h;
    for m in 0..30 {
        sum += (if m % 2 == 0 { 1.0 } else { -1.0 }) * pw / (gm1 * gm2);
        gm1 *= m as f64 + 1.5;
        gm2 *= m as f64 + 2.5;
        pw *= h * h;
    }
    sum
}

#[test]
fn loudspeaker_radiated_spl() {
    let (re, le, bl, mms, kms, rms, sd, rho, c) =
        (5.6f64, 0.6e-3f64, 7.4f64, 0.0185f64, 4010.0f64, 1.1f64, 0.0132f64, 1.204f64, 343.0f64);
    let res = run(&demo_id("el_loudspeaker_radiation"), 0);
    let spl = res.spectra.iter().find(|s| s.comp == "Radiation" && s.name == "SPL at (1, 0, 0)").unwrap_or_else(|| {
        panic!("spectra: {:?}", res.spectra.iter().map(|s| format!("{}|{}", s.comp, s.name)).collect::<Vec<_>>())
    });
    let k = spl.freq.iter().position(|f| (*f - 300.0).abs() < 1e-6).expect("300 Hz line");
    let got = spl.data[k];
    // Simulated cone velocity amplitude over the last whole periods vs the exact loaded electro-mechanical steady
    // state. Euler implicit with dt = 0.5 us is 0.02 % at 300 Hz; the largest error is the peak sampling of the 33
    // samples per period (out_dt = 100 us): 1 - cos(w out_dt / 2) = 0.44 %, so 0.6 %.
    let w = std::f64::consts::TAU * 300.0;
    let v_peak = (2.0 * re).sqrt();
    let ze = C::new(re, w * le);
    let a_cone = 0.0648f64;
    let ka2 = 2.0 * w / c * a_cone;
    let area = std::f64::consts::PI * a_cone * a_cone;
    let z_r = rho * c * area * C::new(1.0 - 2.0 * bessel_j1(ka2) / ka2, 2.0 * struve_h1(ka2) / ka2);
    let zm = C::new(rms, w * mms - kms / w) + z_r;
    let u_exact = (C::new(v_peak, 0.0) / (ze * zm / bl + bl)).norm();
    let u = channel(&res, "Woofer", "velocity");
    let k0 = res.time.iter().position(|t| *t >= 0.15).unwrap();
    let u_amp = u[k0..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
    measure("loudspeaker_cone_velocity_ms", u_amp, u_exact);
    assert_rel_below(u_amp, u_exact, 0.006, "cone velocity amplitude");
    // On-axis SPL at 1 m between the free-space monopole and the infinite-baffle half-space limits of Q = S_d u.
    let q = sd * u_exact;
    let spl_free = 20.0 * (rho * w * q / (4.0 * std::f64::consts::PI) / 2f64.sqrt() / 2e-5).log10();
    let spl_baffle = 20.0 * (rho * 300.0 * q / 2f64.sqrt() / 2e-5).log10();
    measure("loudspeaker_spl_db", got, 0.5 * (spl_free + spl_baffle));
    assert!(
        got > spl_free - 0.5 && got < spl_baffle + 0.5,
        "SPL {got:.3} dB outside the free-space {spl_free:.3} dB .. infinite-baffle {spl_baffle:.3} dB limits"
    );
    // Neighbouring analysis lines carry (almost) nothing: the tone sits on the 300 Hz bin
    assert!(spl.data[k] - spl.data[k - 1] > 20.0);
}
