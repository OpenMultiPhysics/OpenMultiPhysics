//! Classic circuit calculators (Ohm's law, dividers, series / parallel combinations, RC / RL / RLC
//! time constants and resonance, reactance and impedance, first-order and Butterworth filters,
//! power and power factor, LED resistor, ideal DC/DC converter sizing). Pure functions, used to
//! size the examples and as closed-form references of the tests.

use num_complex::Complex64;
use std::f64::consts::{PI, TAU};

/// (name, formula) of the calculators, for the documentation.
pub fn catalogue() -> Vec<(&'static str, &'static str)> {
    vec![
        ("Ohm's law / power", "V = I·R, P = V·I = I²R = V²/R"),
        ("Series / parallel resistors", "R = ΣRk; 1/R = Σ1/Rk"),
        ("Voltage divider", "Vout = Vin·R2/(R1 + R2)"),
        ("Current divider", "I1 = I·R2/(R1 + R2)"),
        ("RC / RL time constant", "τ = R·C, τ = L/R; 10–90 % rise time 2.197·τ; f_c = 1/(2πτ)"),
        ("LC / RLC resonance", "f0 = 1/(2π√(LC)); series Q = (1/R)√(L/C), ζ = R/2·√(C/L)"),
        ("Reactance / impedance", "X_L = 2πfL, X_C = 1/(2πfC), Z = R + j(X_L − X_C)"),
        ("First-order filters", "|H| = 1/√(1 + (f/f_c)²), phase −atan(f/f_c)"),
        ("Butterworth LC ladder", "g_k = 2·sin((2k − 1)π/(2n)); L = g·R/ω_c, C = g/(R·ω_c)"),
        ("Power and power factor", "S = V·I, P = S·cos φ, Q = S·sin φ; correction C = P·(tan φ1 − tan φ2)/(2π f V²)"),
        ("Three-phase power", "P = √3·V_LL·I_L·cos φ"),
        ("LED series resistor", "R = (Vs − Vf)/I"),
        ("Buck converter", "D = Vout/Vin, ΔI_L = (Vin − Vout)·D/(L·f_sw), ΔV = ΔI_L/(8·C·f_sw)"),
        ("Boost converter", "D = 1 − Vin/Vout, ΔI_L = Vin·D/(L·f_sw), ΔV = Iout·D/(C·f_sw)"),
        ("Decibels", "dB = 20·log10(V2/V1) = 10·log10(P2/P1)"),
    ]
}

pub fn series(r: &[f64]) -> f64 {
    r.iter().sum()
}

pub fn parallel(r: &[f64]) -> f64 {
    1.0 / r.iter().map(|x| 1.0 / x).sum::<f64>()
}

pub fn divider_vout(vin: f64, r1: f64, r2: f64) -> f64 {
    vin * r2 / (r1 + r2)
}

/// R2 for a wanted output voltage.
pub fn divider_r2(vin: f64, vout: f64, r1: f64) -> f64 {
    r1 * vout / (vin - vout)
}

pub fn current_divider(i: f64, r1: f64, r2: f64) -> f64 {
    i * r2 / (r1 + r2)
}

pub fn rc_tau(r: f64, c: f64) -> f64 {
    r * c
}

pub fn rc_cutoff(r: f64, c: f64) -> f64 {
    1.0 / (TAU * r * c)
}

/// R for a cutoff frequency with a given C.
pub fn rc_r_for_cutoff(fc: f64, c: f64) -> f64 {
    1.0 / (TAU * fc * c)
}

/// 10–90 % rise time of a first-order system.
pub fn rise_time(tau: f64) -> f64 {
    2.197_224_577 * tau
}

pub fn lc_resonance(l: f64, c: f64) -> f64 {
    1.0 / (TAU * (l * c).sqrt())
}

/// Quality factor of the series RLC circuit.
pub fn rlc_series_q(r: f64, l: f64, c: f64) -> f64 {
    (l / c).sqrt() / r
}

/// Damping ratio ζ = R/2·√(C/L) of the series RLC circuit.
pub fn rlc_series_zeta(r: f64, l: f64, c: f64) -> f64 {
    0.5 * r * (c / l).sqrt()
}

/// Damped natural frequency [Hz] of the series RLC circuit (0 if over-damped).
pub fn rlc_damped_freq(r: f64, l: f64, c: f64) -> f64 {
    let w0 = 1.0 / (l * c).sqrt();
    let z = rlc_series_zeta(r, l, c);
    if z >= 1.0 { 0.0 } else { w0 * (1.0 - z * z).sqrt() / TAU }
}

/// Step response of the series RLC circuit (capacitor voltage for a step of height `v`): analytic, any damping.
pub fn rlc_step_capacitor_voltage(r: f64, l: f64, c: f64, v: f64, t: f64) -> f64 {
    let w0 = 1.0 / (l * c).sqrt();
    let z = rlc_series_zeta(r, l, c);
    if (z - 1.0).abs() < 1e-9 {
        return v * (1.0 - (1.0 + w0 * t) * (-w0 * t).exp());
    }
    if z < 1.0 {
        let wd = w0 * (1.0 - z * z).sqrt();
        v * (1.0 - (-z * w0 * t).exp() * ((wd * t).cos() + z * w0 / wd * (wd * t).sin()))
    } else {
        let s = w0 * (z * z - 1.0).sqrt();
        let (s1, s2) = (-z * w0 + s, -z * w0 - s);
        v * (1.0 + (s2 * (s1 * t).exp() - s1 * (s2 * t).exp()) / (s1 - s2))
    }
}

pub fn xl(f: f64, l: f64) -> f64 {
    TAU * f * l
}

pub fn xc(f: f64, c: f64) -> f64 {
    1.0 / (TAU * f * c)
}

/// Impedance of a series R-L-C branch.
pub fn z_series_rlc(f: f64, r: f64, l: f64, c: f64) -> Complex64 {
    Complex64::new(r, xl(f, l) - if c > 0.0 { xc(f, c) } else { 0.0 })
}

/// Transfer function of the first-order RC low-pass.
pub fn rc_lowpass(f: f64, fc: f64) -> Complex64 {
    Complex64::new(1.0, 0.0) / Complex64::new(1.0, f / fc)
}

/// Transfer function of the first-order RC high-pass.
pub fn rc_highpass(f: f64, fc: f64) -> Complex64 {
    let s = Complex64::new(0.0, f / fc);
    s / (Complex64::new(1.0, 0.0) + s)
}

/// Transfer function C-voltage / source of the series RLC low-pass.
pub fn rlc_lowpass(f: f64, r: f64, l: f64, c: f64) -> Complex64 {
    let s = Complex64::new(0.0, TAU * f);
    Complex64::new(1.0, 0.0) / (Complex64::new(1.0, 0.0) + s * r * c + s * s * l * c)
}

/// Element values of an n-th order Butterworth low-pass ladder (starting with a shunt capacitor, doubly
/// terminated by `r` ohms), cutoff `fc`: (is_inductor, value) per element from the source side.
pub fn butterworth_ladder(n: usize, fc: f64, r: f64) -> Vec<(bool, f64)> {
    let wc = TAU * fc;
    (1..=n)
        .map(|k| {
            let g = 2.0 * ((2 * k - 1) as f64 * PI / (2 * n) as f64).sin();
            if k % 2 == 1 { (false, g / (r * wc)) } else { (true, g * r / wc) }
        })
        .collect()
}

pub fn apparent_power(v: f64, i: f64) -> f64 {
    v * i
}

/// Capacitance for power factor correction from `pf1` to `pf2` at `p` watts, `v` volts RMS, `f` Hz.
pub fn pf_correction_c(p: f64, v: f64, f: f64, pf1: f64, pf2: f64) -> f64 {
    p * (pf1.acos().tan() - pf2.acos().tan()) / (TAU * f * v * v)
}

pub fn three_phase_power(v_ll: f64, i_l: f64, pf: f64) -> f64 {
    3.0f64.sqrt() * v_ll * i_l * pf
}

pub fn led_resistor(vs: f64, vf: f64, i: f64) -> f64 {
    (vs - vf) / i
}

/// Buck converter in continuous conduction: (duty, inductor ripple current, output voltage ripple).
pub fn buck(vin: f64, vout: f64, l: f64, c: f64, fsw: f64) -> (f64, f64, f64) {
    let d = vout / vin;
    let di = (vin - vout) * d / (l * fsw);
    (d, di, di / (8.0 * c * fsw))
}

/// Inductance of a buck converter for a wanted ripple current.
pub fn buck_inductance(vin: f64, vout: f64, fsw: f64, ripple: f64) -> f64 {
    (vin - vout) * (vout / vin) / (ripple * fsw)
}

/// Boost converter in continuous conduction: (duty, inductor ripple current, output voltage ripple).
pub fn boost(vin: f64, vout: f64, iout: f64, l: f64, c: f64, fsw: f64) -> (f64, f64, f64) {
    let d = 1.0 - vin / vout;
    (d, vin * d / (l * fsw), iout * d / (c * fsw))
}

pub fn db20(ratio: f64) -> f64 {
    20.0 * ratio.abs().max(1e-300).log10()
}
