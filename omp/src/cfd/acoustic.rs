//! Tonal rotor noise from the CFD loads: Gutin's far-field formula for the steady loading noise of
//! a propeller (thrust and torque as compact rotating sources at an effective radius 0.8 R).
//!
//! RMS sound pressure of harmonic m of the blade passing frequency (B blades, Ω rad/s) at distance r and
//! angle θ from the thrust axis (Gutin 1936; Goldstein, *Aeroacoustics*, 1976):
//!
//! p_m = m·B·Ω / (2√2·π·c·r) · | −T·cos θ + Q·c / (Ω·R_e²) | · J_{mB}(m·B·Ω·R_e·sin θ / c)

use std::f64::consts::PI;

/// Bessel function of the first kind J_n(x), n ≥ 0 (power series below x = 25, asymptotic above).
pub fn bessel_j(n: u32, x: f64) -> f64 {
    let x = x.abs();
    if x == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    if x < 25.0 + 0.5 * n as f64 {
        // term_k = (−1)^k (x/2)^(2k+n) / (k! (k+n)!)
        let h = 0.5 * x;
        let mut ln_t0 = n as f64 * h.ln();
        for i in 1..=n {
            ln_t0 -= (i as f64).ln();
        }
        let mut term = ln_t0.exp();
        let mut sum = term;
        for k in 0..200 {
            term *= -h * h / ((k + 1) as f64 * (k + 1 + n) as f64);
            sum += term;
            if term.abs() < 1e-17 * sum.abs().max(1e-300) {
                break;
            }
        }
        sum
    } else {
        (2.0 / (PI * x)).sqrt() * (x - 0.5 * n as f64 * PI - 0.25 * PI).cos()
    }
}

/// Tonal noise of a rotor: RMS pressure [Pa] of the first `harmonics` blade passing harmonics.
#[allow(clippy::too_many_arguments)]
pub fn gutin(blades: usize, omega: f64, radius: f64, thrust: f64, torque: f64, dist: f64, theta: f64, c0: f64, harmonics: usize) -> Vec<f64> {
    let w = omega.abs();
    if w < 1e-6 || dist <= 0.0 {
        return vec![0.0; harmonics];
    }
    let re = 0.8 * radius;
    (1..=harmonics)
        .map(|m| {
            let mb = (m * blades) as f64;
            let load = (-thrust * theta.cos() + torque.abs() * c0 / (w * re * re)).abs();
            mb * w / (2.0 * 2f64.sqrt() * PI * c0 * dist) * load * bessel_j(mb as u32, mb * w * re * theta.sin() / c0).abs()
        })
        .collect()
}

/// Sound pressure level [dB re 20 µPa] of an RMS pressure.
pub fn spl(p_rms: f64) -> f64 {
    20.0 * (p_rms.max(1e-12) / 2e-5).log10()
}

/// Overall level of several tones [dB].
pub fn oaspl(p: &[f64]) -> f64 {
    spl(p.iter().map(|x| x * x).sum::<f64>().sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bessel_values() {
        assert!((bessel_j(0, 1.0) - 0.765_197_686_6).abs() < 1e-9);
        assert!((bessel_j(2, 3.0) - 0.486_091_260_6).abs() < 1e-9);
        assert!((bessel_j(10, 5.0) - 0.001_467_802_647).abs() < 1e-10);
    }
}
