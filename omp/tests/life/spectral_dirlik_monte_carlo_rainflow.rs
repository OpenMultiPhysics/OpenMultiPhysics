//! Monte-Carlo check of the spectral methods against rainflow counting of a simulated Gaussian history:
//! 300 random-phase sinusoids with jittered frequencies in 60 ... 140 Hz (unit amplitude, so m0 = 150), sampled at 1 kHz for 100 s
//! (about 11200 cycles), stress exponent k = 3. A Python replica of this generator and of the counting gives
//! rainflow / Dirlik = 0.958 and rainflow / Bendat narrow band = 0.920 (Dirlik / Bendat narrow band = 0.95955, the closed-form value of the flat 60 ... 140 Hz band): Dirlik
//! predicts the counted damage within the statistical scatter (8 %), while Bendat's E[0+] narrow-band bound overshoots
//! by about 9 %. The Welch PSD route (`analyze_stress`, 8 segments) reproduces the Dirlik damage computed from the exact
//! line spectrum within 3 % (replica: 0.998).
//!
//! The 0.85 ... 0.96 rainflow window comes from that replica, which evaluates the same Dirlik and narrow-band formulas on
//! the same generator; the counted damage is the independent part (rainflow of the simulated history), and the 8 % scatter
//! around Dirlik is what the check asserts. The Dirlik / narrow-band ratio of the 300 jittered lines is compared with
//! the closed-form value of the continuous flat band (Dirlik 1985 with the analytic moments `m_n = (f2^(n+1) -
//! f1^(n+1)) / (n + 1)`, k = 3), 0.9595488: the jitter of the lines moves it by 2e-5 relative (measured), the check
//! allows 5e-5.

use crate::common::*;
use omp::life::monitor::*;
use omp::life::rainflow::rainflow;
use omp::life::sn::SnCurve;
use omp::life::spectral::*;
use std::f64::consts::PI;

fn lcg(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn dirlik_matches_rainflow_of_a_simulated_wide_band_process() {
    let mut s = 12345u64;
    let (n_sin, f1, f2) = (300usize, 60.0, 140.0);
    let df = (f2 - f1) / n_sin as f64;
    let lines: Vec<(f64, f64)> = (0..n_sin)
        .map(|j| {
            let u = lcg(&mut s);
            let f = f1 + (j as f64 + u) * df;
            let ph = 2.0 * PI * lcg(&mut s);
            (f, ph)
        })
        .collect();
    let (dt, n) = (1e-3, 100_000usize);
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 * dt;
            lines.iter().map(|(f, ph)| (2.0 * PI * f * t + ph).cos()).sum::<f64>()
        })
        .collect();
    // exact line moments
    let mom = |p: i32| lines.iter().map(|(f, _)| 0.5 * f.powi(p)).sum::<f64>();
    let m = Moments { m0: mom(0), m1: mom(1), m2: mom(2), m4: mom(4) };
    assert!((m.m0 - 150.0).abs() < 1e-9);
    // Basquin with k = 3: sigma_a = 3000 MPa (2N)^(-1/3), stress = 1e6 Pa per unit
    let curve = SnCurve::basquin(3000e6, -1.0 / 3.0);
    let (k, kc) = (curve.k_exp(), curve.k_const());
    let stress: Vec<f64> = x.iter().map(|v| v * 1e6).collect();
    let d_rf = curve.miner(&rainflow(&stress, 0.0));
    let span = (n - 1) as f64 * dt;
    // the moments are in unit^2: 1e6 Pa per unit scales them by 1e12
    let m_pa = Moments { m0: m.m0 * 1e12, m1: m.m1 * 1e12, m2: m.m2 * 1e12, m4: m.m4 * 1e12 };
    let d_dk_pa = damage_dirlik(&m_pa, k, kc, span);
    let d_nb_pa = damage_narrow_band(&m_pa, k, kc, span);
    let (r_dk, r_nb) = (d_rf / d_dk_pa, d_rf / d_nb_pa);
    crate::common::measure("rainflow_over_dirlik", r_dk, 1.0);
    crate::common::measure("rainflow_over_nb", r_nb, f64::NAN);
    // closed form of the flat 60-140 Hz band for k = 3 (see the header)
    const DIRLIK_OVER_NB: f64 = 0.9595488;
    crate::common::measure("dirlik_over_nb", d_dk_pa / d_nb_pa, DIRLIK_OVER_NB);
    assert!((r_dk - 1.0).abs() < 0.08, "rainflow / Dirlik = {r_dk}");
    // Bendat's E[0+] narrow-band bound is conservative (rainflow < NB) and Dirlik is closer to rainflow than NB
    assert!(r_nb > 0.85 && r_nb < 0.96, "rainflow / narrow band = {r_nb}");
    assert!((r_dk - 1.0).abs() < (r_nb - 1.0).abs(), "Dirlik ({r_dk}) should track rainflow closer than NB ({r_nb})");
    assert!(rel(d_dk_pa / d_nb_pa, DIRLIK_OVER_NB) < 5e-5, "Dirlik / NB = {}", d_dk_pa / d_nb_pa);

    // the Welch PSD route of the monitor engine
    let t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
    let a = StressAnalysis {
        curve: curve.clone(),
        gate: 0.0,
        nseg: 8,
        f_min: 0.0,
        f_max: 0.0,
        steinberg: Steinberg { z_allow: 1.0, n_ref: 2e7, b: 6.4 },
        fn_hz: 0.0,
    };
    let r = analyze_stress(&t, &stress, METHODS[1], &a).unwrap();
    let d_welch = r.get("damage (Dirlik)").unwrap();
    assert!(rel(d_welch, d_dk_pa) < 0.03, "Welch Dirlik {d_welch} vs line spectrum {d_dk_pa}");
    assert!(rel(r.get("damage").unwrap(), d_welch) < 1e-12);
    assert!(r.get("damage (narrow band)").unwrap() > d_welch);
    assert!(rel(r.get("stress rms").unwrap(), 150f64.sqrt() * 1e6) < 0.01);
    // and the rainflow method through the same entry point equals the direct count
    let rr = analyze_stress(&t, &stress, METHODS[0], &a).unwrap();
    assert!(rel(rr.get("damage").unwrap(), d_rf) < 1e-12);
}
