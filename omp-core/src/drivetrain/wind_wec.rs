//! Wind-turbine turbulence synthesis (IEC 61400-1 Kaimal PSD) and White-Etching-Crack (WEC)
//! bearing roller-sliding frictional energy density criterion linked to [`crate::bearing`]
//! and [`crate::life`].
//!
//! References:
//! * IEC 61400-1 Ed. 3/4, *Wind energy generation systems — Design requirements* (Kaimal spectral model).
//! * M. Shinozuka & G. Deodatis, "Simulation of stochastic processes by spectral representation,"
//!   *Appl. Mech. Rev.* 44(4), 191–204, 1991.
//! * W. Kruhöffer & J. Loos, "Analysis of micro-slip and frictional energy dissipation in
//!   cylindrical roller bearings for WEC assessment," *Tribol. Trans.* 60(3), 516–529, 2017.
//!
//! All quantities use SI units (m, s, kg, Pa, N, J, W, Hz).

use crate::bearing::rolling::{PointContact, e_eff};
use crate::life::bearing::{BearingKind, l10_mrev, mrev_to_hours};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// IEC 61400-1 longitudinal turbulence scale parameter $\Lambda_1 = \min(0.7 z_{\text{hub}}, 42\text{ m})$ [m].
#[inline]
pub fn iec_turbulence_length_scale_m(z_hub_m: f64) -> f64 {
    (0.7 * z_hub_m.max(1.0)).min(42.0)
}

/// IEC 61400-1 Kaimal longitudinal wind power spectral density $S_u(f)$ [$\text{m}^2/(\text{s}^2\cdot\text{Hz})$]:
/// $$S_u(f) = \frac{4 \sigma_u^2 (L_u / V_{\text{hub}})}{(1 + 6 f L_u / V_{\text{hub}})^{5/3}}$$
/// where $L_u = 8.1 \Lambda_1$ and $\int_0^\infty S_u(f)\, df = \sigma_u^2$ identically.
#[inline]
pub fn kaimal_psd_u(f_hz: f64, v_hub_mps: f64, l_u_m: f64, sigma_u_mps: f64) -> f64 {
    let tau = l_u_m.max(1e-3) / v_hub_mps.max(0.1);
    4.0 * sigma_u_mps * sigma_u_mps * tau / (1.0 + 6.0 * f_hz.max(0.0) * tau).powf(5.0 / 3.0)
}

/// IEC 61400-1 Kaimal lateral PSD $S_v(f)$ ($L_v = 2.7 \Lambda_1$, $\sigma_v = 0.8 \sigma_u$).
#[inline]
pub fn kaimal_psd_v(f_hz: f64, v_hub_mps: f64, lambda1_m: f64, sigma_u_mps: f64) -> f64 {
    kaimal_psd_u(f_hz, v_hub_mps, 2.7 * lambda1_m, 0.8 * sigma_u_mps)
}

/// IEC 61400-1 Kaimal vertical PSD $S_w(f)$ ($L_w = 0.66 \Lambda_1$, $\sigma_w = 0.5 \sigma_u$).
#[inline]
pub fn kaimal_psd_w(f_hz: f64, v_hub_mps: f64, lambda1_m: f64, sigma_u_mps: f64) -> f64 {
    kaimal_psd_u(f_hz, v_hub_mps, 0.66 * lambda1_m, 0.5 * sigma_u_mps)
}

/// Parameters for Shinozuka multi-harmonic Kaimal wind time-series synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KaimalWindParams {
    /// Mean hub-height wind speed $V_{\text{hub}}$ [m/s].
    pub v_hub_mps: f64,
    /// Hub height $z_{\text{hub}}$ [m].
    pub z_hub_m: f64,
    /// Longitudinal standard deviation $\sigma_u$ [m/s] (IEC Class A NTM $\approx 0.16(0.75 V + 5.6)$).
    pub sigma_u_mps: f64,
    /// Minimum/maximum spectral frequencies [Hz].
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    /// Number of harmonic components.
    pub n_harmonics: usize,
    /// Deterministic PRNG seed for phase angles $\phi_k \in [0, 2\pi)$.
    pub seed: u64,
}

impl Default for KaimalWindParams {
    fn default() -> Self {
        let v = 12.0;
        Self {
            v_hub_mps: v,
            z_hub_m: 90.0,
            sigma_u_mps: 0.16 * (0.75 * v + 5.6),
            f_min_hz: 1.0e-3,
            f_max_hz: 5.0,
            n_harmonics: 256,
            seed: 2025,
        }
    }
}

/// Synthesized turbulent wind speed record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindSeries {
    pub times_s: Vec<f64>,
    pub u_mps: Vec<f64>,
    pub mean_mps: f64,
    pub std_mps: f64,
    pub l_u_m: f64,
}

/// Synthesizes a stationary longitudinal wind-speed time series via Shinozuka's spectral
/// superposition $u(t) = V_{\text{hub}} + \sum_{k} \sqrt{2 S_u(f_k) \Delta f_k} \cos(2\pi f_k t + \phi_k)$.
pub fn synthesize_kaimal_wind(params: &KaimalWindParams, duration_s: f64, dt_s: f64) -> WindSeries {
    let lambda1 = iec_turbulence_length_scale_m(params.z_hub_m);
    let l_u = 8.1 * lambda1;
    let n_h = params.n_harmonics.max(16);
    let f0 = params.f_min_hz.max(1e-5);
    let f1 = params.f_max_hz.max(f0 * 2.0);
    let ratio = (f1 / f0).ln() / (n_h as f64);

    let mut rng = ChaCha8Rng::seed_from_u64(params.seed);
    let mut freqs = Vec::with_capacity(n_h);
    let mut amps = Vec::with_capacity(n_h);
    let mut phases = Vec::with_capacity(n_h);
    for k in 0..n_h {
        let fa = f0 * (ratio * (k as f64)).exp();
        let fb = f0 * (ratio * ((k + 1) as f64)).exp();
        let fc = 0.5 * (fa + fb);
        let df = fb - fa;
        let su = kaimal_psd_u(fc, params.v_hub_mps, l_u, params.sigma_u_mps);
        freqs.push(fc);
        amps.push((2.0 * su * df).sqrt());
        phases.push(rng.random_range(0.0..(2.0 * PI)));
    }

    let dt = dt_s.max(1e-4);
    let n_t = (duration_s / dt).round().max(1.0) as usize;
    let mut times = Vec::with_capacity(n_t + 1);
    let mut u_mps = Vec::with_capacity(n_t + 1);
    for j in 0..=n_t {
        let t = j as f64 * dt;
        let mut u = params.v_hub_mps;
        for k in 0..n_h {
            u += amps[k] * (2.0 * PI * freqs[k] * t + phases[k]).cos();
        }
        times.push(t);
        u_mps.push(u.max(0.0));
    }

    let mean = u_mps.iter().sum::<f64>() / (u_mps.len() as f64);
    let var = u_mps.iter().map(|&u| (u - mean).powi(2)).sum::<f64>() / (u_mps.len() as f64);
    WindSeries { times_s: times, u_mps, mean_mps: mean, std_mps: var.sqrt(), l_u_m: l_u }
}

/// Bearing contact specification for White-Etching-Crack (WEC) roller-sliding energy accumulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WecContactSpec {
    /// Bearing family (point ball vs. line roller).
    pub kind: BearingKind,
    /// Dynamic load rating $C$ [N] for ISO 281 $L_{10}$ rating life.
    pub c_dyn_n: f64,
    /// Roller / ball diameter $D$ [m].
    pub element_diameter_m: f64,
    /// Pitch diameter $d_m$ [m].
    pub pitch_diameter_m: f64,
    /// Effective roller length $l_{\text{eff}}$ [m] (for line contact).
    pub roller_length_m: f64,
    /// Elastic properties (default bearing steel: $E = 208\text{ GPa}, \nu = 0.3$).
    pub e_steel_pa: f64,
    pub nu_steel: f64,
    /// Boundary / mixed-EHL friction coefficient $\mu$ during sliding transient.
    pub friction_coeff: f64,
    /// Critical cumulative frictional energy density threshold $E_{f,\text{crit}}$ [J/m²].
    pub critical_energy_density_j_m2: f64,
}

impl Default for WecContactSpec {
    fn default() -> Self {
        Self {
            kind: BearingKind::Roller,
            c_dyn_n: 3.5e5,
            element_diameter_m: 0.028,
            pitch_diameter_m: 0.240,
            roller_length_m: 0.036,
            e_steel_pa: 2.08e11,
            nu_steel: 0.30,
            friction_coeff: 0.08,
            critical_energy_density_j_m2: 1.0e8,
        }
    }
}

/// Instantaneous WEC contact stress & frictional dissipation rate sample.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WecSample {
    pub time_s: f64,
    pub load_n: f64,
    pub hertz_pressure_pa: f64,
    pub slip_velocity_mps: f64,
    pub friction_power_density_w_m2: f64,
    pub cumulative_energy_density_j_m2: f64,
}

/// Summary of WEC frictional energy accumulation and ISO 281 bearing life.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WecSummary {
    pub peak_hertz_pressure_pa: f64,
    pub peak_slip_velocity_mps: f64,
    pub total_frictional_energy_density_j_m2: f64,
    pub wec_risk_ratio: f64,
    pub iso281_l10_mrev: f64,
    pub iso281_l10_hours: f64,
}

/// Computes Hertzian max contact pressure [Pa] for the most loaded rolling element under radial load `q_n`.
#[inline]
pub fn hertz_max_pressure_pa(spec: &WecContactSpec, q_n: f64) -> f64 {
    let q = q_n.max(0.0);
    if q <= 0.0 {
        return 0.0;
    }
    let ep = e_eff(spec.e_steel_pa, spec.nu_steel, spec.e_steel_pa, spec.nu_steel);
    let gamma = (spec.element_diameter_m / spec.pitch_diameter_m.max(1e-4)).clamp(0.0, 0.8);
    let r_inner = 0.5 * spec.element_diameter_m / (1.0 - gamma); // wait: 1/R_x = 2/D + 2/d_i = 2/(D(1-gamma))
    let r_x = 0.5 * spec.element_diameter_m * (1.0 - gamma);
    match spec.kind {
        BearingKind::Ball => {
            let r_y = 0.52 * spec.element_diameter_m / (2.0 * 0.52 - 1.0);
            PointContact::new(r_x, r_y, ep).max_pressure(q)
        }
        BearingKind::Roller => {
            let _ = r_inner;
            let q_prime = q / spec.roller_length_m.max(1e-4);
            // Line contact Hertz max pressure: p0 = sqrt(q' * E' / (2 * pi * r_x))
            (q_prime * ep / (2.0 * PI * r_x.max(1e-6))).sqrt()
        }
    }
}

/// Integrates the Kruhöffer–Loos WEC frictional energy density $E_f = \int \mu \, p_{\text{Hertz}}(t) |v_{\text{slip}}(t)|\, dt$
/// over a time-series of `(time_s, radial_load_n, slip_velocity_mps, shaft_rpm)` samples (e.g. a grid-fault LVRT reversal).
pub fn simulate_wec_transient(
    spec: &WecContactSpec,
    history: &[(f64, f64, f64, f64)],
) -> (Vec<WecSample>, WecSummary) {
    let mut samples = Vec::with_capacity(history.len());
    let mut e_cum = 0.0_f64;
    let mut peak_p = 0.0_f64;
    let mut peak_v = 0.0_f64;
    let mut sum_p3 = 0.0_f64;
    let mut sum_rpm = 0.0_f64;
    let mut sum_dt = 0.0_f64;

    for (idx, &(t, load_n, v_slip, rpm)) in history.iter().enumerate() {
        let q_elem = (load_n.abs() * 0.35).max(0.0); // representative max-loaded roller share
        let p_h = hertz_max_pressure_pa(spec, q_elem);
        let q_f = spec.friction_coeff * p_h * v_slip.abs();
        if idx > 0 {
            let dt = (t - history[idx - 1].0).max(0.0);
            let prev: &WecSample = &samples[idx - 1];
            e_cum += 0.5 * (prev.friction_power_density_w_m2 + q_f) * dt;
            let p_avg = 0.5 * (history[idx - 1].1.abs() + load_n.abs());
            let r_avg = 0.5 * (history[idx - 1].3.abs() + rpm.abs());
            let exp_p = spec.kind.p();
            sum_p3 += r_avg * p_avg.powf(exp_p) * dt;
            sum_rpm += r_avg * dt;
            sum_dt += dt;
        }
        peak_p = peak_p.max(p_h);
        peak_v = peak_v.max(v_slip.abs());
        samples.push(WecSample {
            time_s: t,
            load_n,
            hertz_pressure_pa: p_h,
            slip_velocity_mps: v_slip,
            friction_power_density_w_m2: q_f,
            cumulative_energy_density_j_m2: e_cum,
        });
    }

    let p_eq = if sum_rpm > 1e-12 {
        (sum_p3 / sum_rpm).powf(1.0 / spec.kind.p())
    } else if !history.is_empty() {
        history[0].1.abs().max(1.0)
    } else {
        1.0
    };
    let n_mean = if sum_dt > 1e-12 { sum_rpm / sum_dt } else { 1500.0 };
    let l10 = l10_mrev(spec.c_dyn_n, p_eq.max(1.0), spec.kind);
    let l10h = mrev_to_hours(l10, n_mean.max(1.0));

    let summary = WecSummary {
        peak_hertz_pressure_pa: peak_p,
        peak_slip_velocity_mps: peak_v,
        total_frictional_energy_density_j_m2: e_cum,
        wec_risk_ratio: e_cum / spec.critical_energy_density_j_m2.max(1.0),
        iso281_l10_mrev: l10,
        iso281_l10_hours: l10h,
    };
    (samples, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kaimal_integral_and_wec_accumulation() {
        let v = 12.0;
        let l_u = 8.1 * iec_turbulence_length_scale_m(90.0);
        let sigma = 1.8;
        let n = 4000;
        let f_min: f64 = 1e-5;
        let f_max: f64 = 500.0;
        let r = (f_max / f_min).ln() / (n as f64);
        let mut integ = 0.0;
        for i in 0..n {
            let fa = f_min * (r * i as f64).exp();
            let fb = f_min * (r * (i + 1) as f64).exp();
            let fm = 0.5 * (fa + fb);
            integ += kaimal_psd_u(fm, v, l_u, sigma) * (fb - fa);
        }
        assert!((integ - sigma * sigma).abs() / (sigma * sigma) < 2e-3);

        let spec = WecContactSpec::default();
        let hist: Vec<_> = (0..=100)
            .map(|k| (k as f64 * 0.01, 50_000.0, 0.5, 1500.0))
            .collect();
        let (_, sum) = simulate_wec_transient(&spec, &hist);
        let exact = spec.friction_coeff * sum.peak_hertz_pressure_pa * 0.5 * 1.0;
        assert!((sum.total_frictional_energy_density_j_m2 - exact).abs() / exact < 1e-12);
    }
}
