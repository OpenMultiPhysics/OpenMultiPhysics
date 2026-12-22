//! Accelerated Life Testing (ALT) physics and statistics engine: acceleration factor (AF) models,
//! equivalent field-time integration from elevated-stress simulation histories, and zero-failure
//! test-duration sizing (Lipson–Sheth / Weibull chi-squared closed form).
//!
//! # Governing Equations (SI temperature in K, activation energy $E_a$ in eV, time in s or h)
//! * **Arrhenius** (Arrhenius 1889; Nelson 1990):
//!   $$\text{AF}_T = \exp\left[\frac{E_a}{k_B}\left(\frac{1}{T_{\text{use}}} - \frac{1}{T_{\text{stress}}}\right)\right]$$
//! * **Peck Temperature–Humidity** (Peck 1986, *IEEE IRPS*):
//!   $$\text{AF}_{\text{Peck}} = \left(\frac{\text{RH}_{\text{stress}}}{\text{RH}_{\text{use}}}\right)^{n_{\text{rh}}}
//!   \exp\left[\frac{E_a}{k_B}\left(\frac{1}{T_{\text{use}}} - \frac{1}{T_{\text{stress}}}\right)\right]$$
//! * **Coffin–Manson / Norris–Landzberg Thermal Cycling AF** (Norris & Landzberg 1969; Pan et al. 2005):
//!   $$\text{AF}_{\text{NL}} = \left(\frac{\Delta T_{\text{stress}}}{\Delta T_{\text{use}}}\right)^{n}
//!   \left(\frac{f_{\text{use}}}{f_{\text{stress}}}\right)^{m}
//!   \exp\left[\frac{E_a}{k_B}\left(\frac{1}{T_{\max,\text{use}}} - \frac{1}{T_{\max,\text{stress}}}\right)\right]$$
//! * **Inverse Power Law (IPL)** (Nelson 1990) for voltage, current, or mechanical stress $S$:
//!   $$\text{AF}_{\text{IPL}} = \left(\frac{S_{\text{stress}}}{S_{\text{use}}}\right)^{n_s}$$
//! * **Combined Arrhenius + Inverse-Power / Eyring–Hallberg–Peck** (Eyring 1935; Hallberg & Peck 1991):
//!   $$\text{AF}_{\text{comb}} = \left(\frac{T_{\text{stress}}}{T_{\text{use}}}\right)^{\alpha_T}
//!   \exp\left[\frac{E_a}{k_B}\left(\frac{1}{T_{\text{use}}} - \frac{1}{T_{\text{stress}}}\right)\right]
//!   \left(\frac{S_{\text{stress}}}{S_{\text{use}}}\right)^{n_s}
//!   \left(\frac{\text{RH}_{\text{stress}}}{\text{RH}_{\text{use}}}\right)^{n_{\text{rh}}}$$
//! * **Equivalent field time** of a time-varying accelerated stress run:
//!   $$t_{\text{eq}}(t) = \frac{1}{3600}\int_0^t \text{AF}(\tau)\,d\tau\;[\text{h}], \qquad
//!   \overline{\text{AF}} = \frac{3600\,t_{\text{eq}}(t_{\text{end}})}{t_{\text{end}} - t_0}$$
//! * **Zero-failure ALT test-duration sizing** (Lipson & Sheth 1973; Nelson 1990; exact Weibull
//!   chi-squared for $r = 0$ failures): for $n$ test units at mean acceleration $\overline{\text{AF}}$
//!   to demonstrate $B_q$ life $L_{q,\text{target}}$ at confidence $C \in (0, 1)$ with Weibull shape $\beta$:
//!   $$t_{\text{test}} = \frac{L_{q,\text{target}}}{\overline{\text{AF}}}
//!   \left(\frac{-\ln(1 - C)}{-n\,\ln(1 - q)}\right)^{1/\beta}$$
//!   Conversely, a zero-failure test of duration $t_{\text{test}}$ demonstrates field $B_q$ life:
//!   $$L_{q,\text{demo}} = \overline{\text{AF}}\,t_{\text{test}}
//!   \left(\frac{-n\,\ln(1 - q)}{-\ln(1 - C)}\right)^{1/\beta}$$

use crate::life::monitor::{Report, find_channel, series, to_kelvin};
use crate::life::project::{ProjectionSpec, select_window, weibull_quantile_ratio};
use crate::life::rainflow;
use crate::life::thermal::KB_EV;
use crate::params::P;
use crate::run::CaseResult;

/// Available ALT acceleration-factor model choices for `ctl_life_alt`.
pub const ALT_MODELS: &[&str] = &[
    "Arrhenius (temperature)",
    "Peck (temperature + humidity)",
    "Norris-Landzberg (thermal cycling)",
    "Inverse Power Law (voltage / stress)",
    "Combined Arrhenius + Inverse-Power (Eyring / Hallberg-Peck)",
];

/// Arrhenius thermal acceleration factor $\text{AF}_T(T_{\text{stress}}, T_{\text{use}}, E_a)$ [-].
/// Temperatures in K, $E_a$ in eV.
pub fn af_arrhenius(t_stress_k: f64, t_use_k: f64, ea_ev: f64) -> f64 {
    if !(t_stress_k > 0.0) || !(t_use_k > 0.0) {
        return 0.0;
    }
    let arg = (ea_ev / KB_EV) * (1.0 / t_use_k - 1.0 / t_stress_k);
    arg.clamp(-500.0, 500.0).exp()
}

/// Peck (1986) temperature–humidity acceleration factor [-].
/// `rh_stress` and `rh_use` are relative humidity in the same units (e.g. % or 0..1, both > 0).
pub fn af_peck(t_stress_k: f64, t_use_k: f64, rh_stress: f64, rh_use: f64, ea_ev: f64, n_rh: f64) -> f64 {
    if !(rh_stress > 0.0) || !(rh_use > 0.0) {
        return 0.0;
    }
    af_arrhenius(t_stress_k, t_use_k, ea_ev) * (rh_stress / rh_use).powf(n_rh)
}

/// Coffin–Manson / Norris–Landzberg thermal-cycling acceleration factor [-].
/// Temperatures in K, swings in K, frequencies in cycles/day, `ea_k` = $E_a / k_B$ [K].
pub fn af_norris_landzberg(
    dt_stress: f64,
    dt_use: f64,
    f_stress_cpd: f64,
    f_use_cpd: f64,
    tmax_stress_k: f64,
    tmax_use_k: f64,
    n_exp: f64,
    m_exp: f64,
    ea_k: f64,
) -> f64 {
    if !(dt_stress > 0.0) || !(dt_use > 0.0) || !(tmax_stress_k > 0.0) || !(tmax_use_k > 0.0) {
        return 0.0;
    }
    let f_term = if m_exp != 0.0 && f_stress_cpd > 0.0 && f_use_cpd > 0.0 {
        (f_use_cpd / f_stress_cpd).powf(m_exp)
    } else {
        1.0
    };
    let t_term = (ea_k * (1.0 / tmax_use_k - 1.0 / tmax_stress_k)).clamp(-500.0, 500.0).exp();
    (dt_stress / dt_use).powf(n_exp) * f_term * t_term
}

/// Inverse Power Law acceleration factor $(S_{\text{stress}} / S_{\text{use}})^n$ [-].
pub fn af_inverse_power(s_stress: f64, s_use: f64, n_exp: f64) -> f64 {
    if !(s_stress > 0.0) || !(s_use > 0.0) {
        return 0.0;
    }
    (s_stress / s_use).powf(n_exp)
}

/// Combined Eyring / Arrhenius + Inverse-Power + Peck acceleration factor [-].
/// Setting `alpha_t = 0.0` gives Arrhenius + IPL + Peck; setting `alpha_t = 1.0` adds the Eyring
/// pre-exponential temperature factor $(T_{\text{stress}} / T_{\text{use}})^{\alpha_T}$.
pub fn af_combined(
    t_stress_k: f64,
    t_use_k: f64,
    ea_ev: f64,
    alpha_t: f64,
    s_stress: f64,
    s_use: f64,
    n_stress: f64,
    rh_stress: f64,
    rh_use: f64,
    n_rh: f64,
) -> f64 {
    let a_t = af_arrhenius(t_stress_k, t_use_k, ea_ev)
        * if alpha_t != 0.0 && t_stress_k > 0.0 && t_use_k > 0.0 { (t_stress_k / t_use_k).powf(alpha_t) } else { 1.0 };
    let a_s = if n_stress != 0.0 { af_inverse_power(s_stress, s_use, n_stress) } else { 1.0 };
    let a_rh = if n_rh != 0.0 && rh_stress > 0.0 && rh_use > 0.0 { (rh_stress / rh_use).powf(n_rh) } else { 1.0 };
    a_t * a_s * a_rh
}

/// Exact zero-failure (and Wilson–Hilferty $r$-failure) upper chi-squared quantile $\chi^2_{C, 2(r+1)} / 2$.
/// For $r = 0$, returns exact $-\ln(1 - C)$.
pub fn chi2_half_quantile(confidence: f64, failures: usize) -> f64 {
    let c = confidence.clamp(1e-6, 1.0 - 1e-9);
    if failures == 0 {
        return -(1.0 - c).ln();
    }
    // Wilson–Hilferty transformation with Abramowitz–Stegun normal quantile.
    let df = 2.0 * (failures as f64 + 1.0);
    let p = 1.0 - c;
    let t = (-2.0 * p.min(1.0 - p).ln()).sqrt();
    let z_mag = t
        - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
    let z = if c >= 0.5 { z_mag } else { -z_mag };
    let w = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
    0.5 * df * w.max(0.0).powi(3)
}

/// Zero-failure ALT test duration [h] per unit required to demonstrate field life `target_bq_h` [h]
/// at failure quantile `q` (e.g. `0.10` for $B_{10}$) with confidence `confidence` (e.g. `0.90`),
/// `sample_size` units on test, Weibull shape `beta`, and mean acceleration factor `af_mean`.
pub fn required_test_duration_h(
    target_bq_h: f64,
    q: f64,
    confidence: f64,
    sample_size: usize,
    beta: f64,
    af_mean: f64,
) -> f64 {
    if !(target_bq_h > 0.0) || !(af_mean > 0.0) || sample_size == 0 || !(beta > 0.0) {
        return f64::INFINITY;
    }
    let num = chi2_half_quantile(confidence, 0);
    let den = (sample_size as f64) * (-(1.0 - q.clamp(1e-6, 0.999)).ln());
    (target_bq_h / af_mean) * (num / den).powf(1.0 / beta)
}

/// Demonstrated field $B_q$ life [h] from a zero-failure ALT run of duration `test_duration_h` [h]
/// on `sample_size` units at mean acceleration `af_mean`, confidence `confidence`, and Weibull shape `beta`.
pub fn demonstrated_bq_life_h(
    test_duration_h: f64,
    q: f64,
    confidence: f64,
    sample_size: usize,
    beta: f64,
    af_mean: f64,
) -> f64 {
    if !(test_duration_h > 0.0) || !(af_mean > 0.0) || sample_size == 0 || !(beta > 0.0) {
        return 0.0;
    }
    let den = chi2_half_quantile(confidence, 0);
    let num = (sample_size as f64) * (-(1.0 - q.clamp(1e-6, 0.999)).ln());
    af_mean * test_duration_h * (num / den).powf(1.0 / beta)
}

/// Integrate instantaneous acceleration factor `af` over times `t` [s] by the trapezoid rule.
/// Returns `(total_equivalent_field_hours, cumulative_equivalent_field_hours_history)`.
pub fn integrate_equivalent_field_time(t: &[f64], af: &[f64]) -> (f64, Vec<f64>) {
    let n = t.len().min(af.len());
    let mut cum_h = vec![0.0; n];
    let mut acc_s = 0.0;
    for i in 1..n {
        let dt = (t[i] - t[i - 1]).max(0.0);
        acc_s += 0.5 * (af[i - 1].max(0.0) + af[i].max(0.0)) * dt;
        cum_h[i] = acc_s / 3600.0;
    }
    (acc_s / 3600.0, cum_h)
}

/// Evaluate `ctl_life_alt` monitor component on a finished simulation result.
pub fn evaluate_alt(p: &P, res: &CaseResult) -> Result<Report, String> {
    let model = p.choice("model");
    let t_skip = p.num("t_skip")?;
    let t_unit = p.choice("t_unit");
    let (_, meta, vals) = find_channel(res, &p.text("meas"))?;
    let (off, t_all, y_all) = series(&res.time, vals, t_skip)?;
    let spec = ProjectionSpec::from_p(p, 2.0, 0.50);
    let win = select_window(&t_all, &spec);
    let t = &t_all[win.start..win.end];
    let n = t.len();
    let span_s = (t[n - 1] - t[0]).max(0.0);
    if !(span_s > 0.0) {
        return Err("ALT monitor needs a positive simulation duration".into());
    }
    let span_h = span_s / 3600.0;

    let t_use_k = p.num("t_use_c")? + 273.15;
    let ea_ev = p.num("ea_ev")?;
    let alpha_t = p.num("eyring_alpha")?;
    let s_use = p.num("stress_use")?;
    let n_stress = p.num("stress_exp")?;
    let rh_use = p.num("rh_use")?;
    let n_rh = p.num("rh_exp")?;

    // Optional secondary stress channel (voltage / current / mechanical stress)
    let stress_q = p.text("stress_meas");
    let s_all: Vec<f64> = if !stress_q.trim().is_empty() {
        let (_, _, sv) = find_channel(res, &stress_q)?;
        let (_, _, ys_all) = series(&res.time, sv, t_skip)?;
        if ys_all.len() < win.end {
            return Err(format!("stress channel '{stress_q}' has fewer samples than primary channel"));
        }
        let sc = p.num("stress_scale")?;
        ys_all.iter().map(|v| (v * sc).abs()).collect()
    } else if model == ALT_MODELS[3] {
        let sc = p.num("stress_scale")?;
        y_all.iter().map(|v| (v * sc).abs()).collect()
    } else {
        vec![p.num("stress_const")?; t_all.len()]
    };

    // Optional humidity channel
    let rh_q = p.text("rh_meas");
    let rh_all: Vec<f64> = if !rh_q.trim().is_empty() {
        let (_, _, rv) = find_channel(res, &rh_q)?;
        let (_, _, yr_all) = series(&res.time, rv, t_skip)?;
        if yr_all.len() < win.end {
            return Err(format!("RH channel '{rh_q}' has fewer samples than primary channel"));
        }
        yr_all
    } else {
        vec![p.num("rh_const")?; t_all.len()]
    };

    let tk_all: Vec<f64> =
        if model == ALT_MODELS[3] { vec![t_use_k; t_all.len()] } else { to_kelvin(&y_all, &meta.unit, &t_unit) };

    // Acceleration factor series of the record samples `[a, b)` (`periodic`: periodic rainflow closure) and a note
    let af_over = |a: usize, b: usize, periodic: bool| -> Result<(Vec<f64>, String), String> {
        let (tk, rh_vec, s_vec) = (&tk_all[a..b], &rh_all[a..b], &s_all[a..b]);
        let n = b - a;
        let span_s = (t_all[b - 1] - t_all[a]).max(0.0);
        let mut af_series = vec![1.0; n];
        let mut note_extra = String::new();

        if model == ALT_MODELS[0] {
            // Arrhenius
            for i in 0..n {
                af_series[i] = af_arrhenius(tk[i], t_use_k, ea_ev);
            }
        } else if model == ALT_MODELS[1] {
            // Peck T + RH
            for i in 0..n {
                af_series[i] = af_peck(tk[i], t_use_k, rh_vec[i], rh_use, ea_ev, n_rh);
            }
        } else if model == ALT_MODELS[2] {
            // Norris-Landzberg thermal cycling AF from rainflow swings of stress history vs field use cycle
            let gate = p.num("gate")?.max(0.0);
            let dt_use = p.num("dt_use")?;
            let f_use = p.num("f_use_cpd")?;
            let tmax_use_k = p.num("tmax_use_c")? + 273.15;
            let nl_n = p.num("nl_n")?;
            let nl_m = p.num("nl_m")?;
            let nl_ea_k = p.num("nl_ea_k")?;
            let cycles = if periodic { rainflow::rainflow_periodic(tk, gate) } else { rainflow::rainflow(tk, gate) };
            let c_tot = rainflow::total_count(&cycles);
            let f_stress = if c_tot > 0.0 {
                let f_set = p.num("f_stress_cpd")?;
                if f_set > 0.0 { f_set } else { (c_tot / (span_s / 86400.0)).max(1e-6) }
            } else {
                f_use
            };
            let af_const = if c_tot > 0.0 {
                // Damage-weighted mean acceleration factor per cycle multiplied by frequency acceleration
                let weighted: f64 = cycles
                    .iter()
                    .map(|c| {
                        let tmax = c.mean + 0.5 * c.range;
                        c.count
                            * af_norris_landzberg(
                                c.range, dt_use, f_stress, f_use, tmax, tmax_use_k, nl_n, nl_m, nl_ea_k,
                            )
                    })
                    .sum();
                let af_per_cycle = weighted / c_tot;
                // Time-based acceleration factor = (cycles/day in test / cycles/day in field) * AF_per_cycle
                let time_af = af_per_cycle * (f_stress / f_use.max(1e-9));
                note_extra = format!(
                    "AF_cycle = {:.3e}, f_test = {:.1}/day vs f_use = {:.1}/day",
                    af_per_cycle, f_stress, f_use
                );
                time_af
            } else {
                0.0
            };
            af_series.fill(af_const);
        } else if model == ALT_MODELS[3] {
            // Inverse Power Law
            for i in 0..n {
                af_series[i] = af_inverse_power(s_vec[i], s_use, n_stress);
            }
        } else {
            // Combined Arrhenius + Inverse-Power / Eyring-Hallberg-Peck
            for i in 0..n {
                let rh_eff = if rh_use > 0.0 && rh_vec[i] > 0.0 { rh_vec[i] } else { 1.0 };
                let rh_u = if rh_use > 0.0 { rh_use } else { 1.0 };
                af_series[i] =
                    af_combined(tk[i], t_use_k, ea_ev, alpha_t, s_vec[i], s_use, n_stress, rh_eff, rh_u, n_rh);
            }
        }
        Ok((af_series, note_extra))
    };
    let (af_series, note_extra) = af_over(win.start, win.end, win.periodic)?;
    // One-time startup part [0, t_split] of a "Startup + steady state" window, spent once at its own acceleration
    let startup = match win.startup_split {
        Some(split) => {
            let (af0, _) = af_over(0, split + 1, false)?;
            let (eq0_h, _) = integrate_equivalent_field_time(&t_all[..=split], &af0);
            Some((eq0_h, (t_all[split] - t_all[0]) / 3600.0))
        }
        None => None,
    };

    let (eq_field_h, hist) = integrate_equivalent_field_time(t, &af_series);
    let af_mean = if span_h > 0.0 { eq_field_h / span_h } else { 0.0 };
    let af_peak = af_series.iter().copied().fold(0.0_f64, f64::max);

    let op_h_yr = spec.op_hours_per_year;
    let duty = spec.duty_factor;
    let beta = spec.weibull_beta;
    let sample_size = p.int("sample_size")?.max(1) as usize;
    let confidence = p.num("confidence")?.clamp(0.05, 0.9999);
    let target_b10_h = p.num("target_b10_h")?.max(0.0);
    let test_time_h_param = p.num("test_duration_h")?.max(0.0);
    let eval_test_h = if test_time_h_param > 0.0 { test_time_h_param } else { span_h };
    // Equivalent field time of the whole test, its duration and its effective acceleration factor. With a startup
    // part the test runs the startup once (at its own acceleration) and then the steady-state period.
    let (eq_test_h, eval_test_h, af_eff) = match startup {
        Some((eq0_h, span0_h)) => {
            let total_h = if test_time_h_param > 0.0 { test_time_h_param } else { span0_h + span_h };
            let eq = eq0_h * (total_h.min(span0_h) / span0_h.max(1e-300)) + af_mean * (total_h - span0_h).max(0.0);
            (eq, total_h, if total_h > 0.0 { eq / total_h } else { 0.0 })
        }
        None => (af_mean * eval_test_h, eval_test_h, af_mean),
    };

    // Projected field operating time from the ALT test duration (either explicit ALT test duration or simulated run).
    let projected_field_h = eq_test_h / duty;
    let projected_field_yr = projected_field_h / op_h_yr;

    // Demonstrated zero-failure B10 field life (Lipson-Sheth / chi-squared) for `sample_size` units over `eval_test_h`.
    let demo_b10_h = demonstrated_bq_life_h(eval_test_h, 0.10, confidence, sample_size, beta, af_eff) / duty;
    let demo_b10_yr = demo_b10_h / op_h_yr;
    let demo_b1_h = demo_b10_h * weibull_quantile_ratio(0.01, 0.10, beta);

    let mut r = Report {
        hist_name: "equivalent field time".into(),
        hist_unit: "h".into(),
        offset: off + win.start,
        hist,
        ..Default::default()
    };
    r.m("mean acceleration factor", af_mean, "-");
    r.m("peak acceleration factor", af_peak, "-");
    r.m("simulated duration", span_h, "h");
    r.m("equivalent field time", eq_field_h, "h");
    if let Some((eq0_h, span0_h)) = startup {
        r.m("startup duration", span0_h, "h");
        r.m("startup equivalent field time", eq0_h, "h");
    }
    r.m("equivalent field years", eq_field_h / op_h_yr, "yr");
    r.m("projected field operating time", projected_field_h, "h");
    r.m("projected field operating life", projected_field_yr, "yr");
    r.m("B10 field life", demo_b10_h, "h");
    r.m("B10 field life (yr)", demo_b10_yr, "yr");
    r.m("B1 life", demo_b1_h, "h");
    if target_b10_h > 0.0 && af_eff > 0.0 {
        let req_h = required_test_duration_h(target_b10_h * duty, 0.10, confidence, sample_size, beta, af_eff);
        r.m("required ALT test duration", req_h, "h");
        r.m("required ALT test duration (days)", req_h / 24.0, "days");
    }
    if spec.design_life_years > 0.0 && demo_b10_yr.is_finite() {
        r.m("life margin", demo_b10_yr / spec.design_life_years, "-");
    }
    let mut notes = vec![format!(
        "{model}: mean AF = {:.3e}, n = {sample_size}, C = {:.0}%, β = {:.2}",
        af_mean,
        100.0 * confidence,
        beta
    )];
    if !note_extra.is_empty() {
        notes.push(note_extra);
    }
    r.note = notes.join("; ");
    Ok(r)
}
