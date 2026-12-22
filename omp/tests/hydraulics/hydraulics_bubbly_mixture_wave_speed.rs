//! Bubbly liquid in a wave pipe (example hyd_bubbly_cavitation): mixture wave speed against Wood / Wylie, and gas
//! release in gaseous cavitation.
//!
//! Line 1 (10 bar): the free air of the Rayleigh–Plesset bubbles at every node lowers the wave speed to
//!   a_m = a / √(1 + α·ρ·a²/K_g)        (Wood 1930; Wylie & Streeter 1993, eq. 1.27 for a gas–liquid mixture)
//! with the void fraction α of isothermal bubbles at equilibrium, α = θ·p_atm/p_g with p_g = p + 2σ/R, and the
//! bubble stiffness K_g = p_g − 2σ/(3R) (surface tension). The bubbles respond quasi-statically: their Minnaert
//! frequency (~10⁵ Hz) is far above the pipe frequency (14 Hz). The period of the valve pressure is 4L/a_m.
//! An independent Python calculation reproduced a_m within 0.15 % with the same scheme (47 reaches); tolerance 2 % (the
//! measured period also contains the small shift of laminar friction, ~0.5 %).
//! Line 2 (2 bar, 0.9 m/s): the reflected wave takes the line into gaseous cavitation (the pressure stays above the
//! vapour pressure, below the saturation pressure of the dissolved air, 0.93 bar against 1.013 bar) and the
//! supersaturated liquid releases air (Henry's law, release time 50 ms): the mean free gas content rises above its
//! initial value 0.002 and is not reabsorbed within the run (absorption time 100 s). The void fraction cannot exceed
//! the Henry equilibrium at the lowest pressure of the line, α_eq = θ_eq(p_min)·p_atm/(p_min + 2σ/R) with
//! θ_eq = θ_tot − B·p/p_atm, θ_tot = 0.002 + 0.09 (air + dissolved air at 1 atm), which is 1.03 % at p_min = 0.927 bar;
//! the release relaxes towards it with the time constant 50 ms during the ~0.12 s the line spends below 1 bar, so the
//! peak reaches 0.5 … 1 of α_eq (the model gives 0.87). A peak above 1 % is not possible with this air content and
//! pressure: the Henry equilibrium of this oil does not allow "several per cent".

use crate::common::*;

#[test]
fn bubbly_mixture_wave_speed() {
    let r = run(&demo_id("hyd_bubbly_cavitation"), 0);
    let (rho, sigma, n_nuc, p_atm) = (857.8, 0.03, 1e11, 101_325.0);
    let a = last(&r, "Line1", "wave speed");
    assert!(rel(a, 1276.6) < 2e-3, "liquid and wall wave speed of the grid {a} m/s");
    // state at rest before the closure
    let i0 = r.time.iter().position(|&t| t >= 0.015).unwrap();
    let theta = channel(&r, "Line1", "free gas content")[i0];
    assert!(rel(theta, 0.002) < 0.01, "initial free gas {theta}");
    let p_in = channel(&r, "Line1", "inlet pressure")[i0];
    let p_out = channel(&r, "Line1", "outlet pressure")[i0];
    let p = 0.5 * (p_in + p_out);
    // isothermal bubbles in equilibrium: α = θ·p_atm/p_g, p_g = p + 2σ/R, V_b = α/n
    let mut alpha = theta * p_atm / p;
    let mut radius = 1e-5;
    for _ in 0..50 {
        radius = (3.0 * alpha / (n_nuc * 4.0 * std::f64::consts::PI)).cbrt();
        alpha = theta * p_atm / (p + 2.0 * sigma / radius);
    }
    let k_g = p + 2.0 * sigma / radius - 2.0 * sigma / (3.0 * radius);
    let a_m = a / (1.0 + alpha * rho * a * a / k_g).sqrt();
    assert!(a_m > 1100.0 && a_m < 1160.0, "Wylie mixture wave speed {a_m} m/s (expected about 1128 m/s)");
    let pv = channel(&r, "Line1", "outlet pressure");
    let t_meas = period(&r.time, &pv, 0.05);
    let a_meas = 4.0 * 20.0 / t_meas;
    assert!(
        rel(a_meas, a_m) < 0.02,
        "measured mixture wave speed {a_meas} m/s vs a_m = {a_m} m/s (bubble-free {a} m/s)"
    );
    // gas volume of the tube at rest: α·V
    let vol = 20.0 * std::f64::consts::PI * 0.01 * 0.01 / 4.0;
    let gv = channel(&r, "Line1", "gas volume")[i0] * 1e-9;
    assert!(
        rel(gv, alpha * vol * (46.0 / 47.0)) < 0.03,
        "gas volume {gv} m³ vs α·V = {} m³ (interior nodes)",
        alpha * vol
    );
    // Line 2: gaseous cavitation and gas release
    let void = channel(&r, "Line2", "largest void fraction");
    let vmax = void.iter().cloned().fold(0.0, f64::max);
    let p_min = channel(&r, "Line2", "minimum pressure").iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(
        p_min < 1.01325e5 && p_min > 0.5e5,
        "the line must fall below the saturation pressure of the air, not to the vapour pressure: {p_min} Pa"
    );
    let (theta_tot, bunsen) = (0.002 + 0.09, 0.09);
    let theta_eq = theta_tot - bunsen * p_min / p_atm;
    // equilibrium void at the lowest pressure, with the bubble radius from α/n_nuc (surface tension 2σ/R)
    let mut alpha_eq = theta_eq * p_atm / p_min;
    for _ in 0..50 {
        let radius = (3.0 * alpha_eq / (n_nuc * 4.0 * std::f64::consts::PI)).cbrt();
        alpha_eq = theta_eq * p_atm / (p_min + 2.0 * sigma / radius);
    }
    // Independent estimate of the release: the free gas of the node at the lowest pressure relaxes first-order
    // towards theta_eq(p) = theta_tot - B p/p_atm with the release time (50 ms) when it is supersaturated and the
    // absorption time (100 s) otherwise, driven by the recorded minimum-pressure history of the line; the void
    // fraction then follows from the same bubble-equilibrium iteration as above.
    let t_min_series = channel(&r, "Line2", "minimum pressure");
    let (tau_rel, tau_abs) = (0.05, 100.0);
    let mut th = 0.002;
    let mut alpha_est_peak = 0.0_f64;
    for k in 1..r.time.len() {
        let h = r.time[k] - r.time[k - 1];
        let pk = t_min_series[k];
        let eq = (theta_tot - bunsen * pk / p_atm).max(0.0);
        let tau = if eq > th { tau_rel } else { tau_abs };
        th = eq + (th - eq) * (-h / tau).exp();
        let mut al = th * p_atm / pk;
        for _ in 0..50 {
            let rad = (3.0 * al / (n_nuc * 4.0 * std::f64::consts::PI)).cbrt();
            al = th * p_atm / (pk + 2.0 * sigma / rad);
        }
        alpha_est_peak = alpha_est_peak.max(al);
    }
    measure("void_peak_vs_release_estimate", vmax, alpha_est_peak);
    measure("void_peak_vs_henry_equilibrium", vmax, alpha_eq);
    // Observed -0.23 %: the estimate integrates the same first-order release (50 ms) from the recorded minimum
    // pressure with the output interval of the run as step; 1 % allows for the interval and for the minimum pressure of
    // the line being taken for the whole of it.
    assert!(
        rel(vmax, alpha_est_peak) < 0.01,
        "largest void fraction {vmax} vs first-order release estimate {alpha_est_peak} (Henry equilibrium {alpha_eq})"
    );
    // The release is first order with a 50 ms time constant, so the peak void reaches 87 % of the Henry equilibrium at
    // the lowest pressure (observed -12.6 %); the bound is 75 %.
    assert!(
        vmax > 0.75 * alpha_eq,
        "largest void fraction {vmax} vs the Henry equilibrium {alpha_eq} at {p_min} Pa: no gaseous cavitation"
    );
    assert!(
        vmax < 1.02 * alpha_eq,
        "largest void fraction {vmax} above the Henry equilibrium {alpha_eq} at {p_min} Pa"
    );
    assert!(vmax > 3.0 * void[0], "largest void fraction {vmax} not above the rest value {}", void[0]);
    let theta2 = last(&r, "Line2", "free gas content");
    measure("theta_end", theta2, th);
    assert!(theta2 > 0.0021, "free gas content after cavitation {theta2} (initial 0.002): no gas release");
}
