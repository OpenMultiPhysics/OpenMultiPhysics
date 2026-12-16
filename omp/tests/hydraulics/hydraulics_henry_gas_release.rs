//! Dissolved and free air (Henry's law): the release / absorption relaxation of the bubbly-liquid model and the
//! Henry-equilibrium bulk modulus of aerated oil.
//!
//! Free gas θ (normal volume per liquid volume) relaxes towards Henry's equilibrium θ_eq(p) = θ_tot − α_B·p/p_ref
//! (at least the stabilized nuclei) with the release time τ_rel when the liquid is supersaturated and the absorption
//! time τ_abs when it is undersaturated (first-order gas release / absorption models after Zielke & Perko 1985 and
//! Wylie 1984; Gholizadeh, Burton & Schoenau 2011 for the dissolved air). At constant pressure the update is
//! exact: θ(t) = θ_eq + (θ₀ − θ_eq)·e^(−t/τ), so two half steps equal one full step to round-off.
//! Henry-equilibrium bulk modulus (dissolving air, Gholizadeh, Burton & Schoenau 2011): per unit liquid volume the
//! free gas occupies V_g(p) = θ_f(p)·(p₀/p)^(1/γ) and K_e = (1 + V_g)/(1/K_l − dV_g/dp). Checks: the derivative
//! against a central difference, K_e = K_l above the critical pressure p_c = p₀·θ_tot/α_B, and the free-air
//! model of Wylie (mixture_bulk) for α_B = 0 to O(α²).

use omp::hyd::fluid::{henry_bulk, mixture_bulk};
use omp::hyd::wave::GasParams;

#[test]
fn henry_gas_release() {
    let par = GasParams {
        n_nuc: 1e11,
        r_min: 2e-6,
        sigma: 0.03,
        kappa: 1.0,
        theta0: 0.002,
        theta_tot: 0.002 + 0.09,
        bunsen: 0.09,
        tau_rel: 0.05,
        tau_abs: 100.0,
        p_ref: 101_325.0,
    };
    // equilibrium: θ_tot − α_B·p/p_ref above the floor of the nuclei
    let p_low = 0.2e5;
    let eq = par.theta_eq(p_low);
    assert!((eq - (0.092 - 0.09 * p_low / 101_325.0)).abs() < 1e-15, "theta_eq {eq}");
    assert!((par.theta_eq(10e5) - par.theta_floor()).abs() < 1e-18, "undersaturated: the nuclei remain");
    let floor = par.theta_floor();
    let v = 4.0 / 3.0 * std::f64::consts::PI * 8e-18;
    assert!((floor - 1e11 * v * (1.0 + 2.0 * 0.03 / (2e-6 * 101_325.0))).abs() < 1e-15, "floor {floor}");
    // release (supersaturated) with τ_rel, exact exponential and semigroup property
    let h = 0.02;
    let one = par.relax(0.002, p_low, h);
    let two = par.relax(par.relax(0.002, p_low, 0.5 * h), p_low, 0.5 * h);
    let exact = eq + (0.002 - eq) * (-h / 0.05_f64).exp();
    assert!((one - exact).abs() < 1e-15 && (two - exact).abs() < 1e-14, "release {one} {two} vs {exact}");
    // absorption (undersaturated) is slow: τ_abs
    let abs = par.relax(0.002, 10e5, 1.0);
    let ex_abs = par.theta_floor() + (0.002 - par.theta_floor()) * (-1.0 / 100.0_f64).exp();
    assert!((abs - ex_abs).abs() < 1e-15, "absorption {abs} vs {ex_abs}");

    // Henry-equilibrium bulk modulus
    let (k_l, theta0, bunsen, p_sat, p0, gamma) = (1.5e9, 0.01, 0.09, 101_325.0, 101_325.0, 1.0);
    let theta_tot = theta0 + bunsen * p_sat / p0;
    let vg = |p: f64| (theta_tot - bunsen * p / p0).max(0.0) * (p0 / p).powf(1.0 / gamma);
    for p in [0.3e5, 0.6e5, 0.9e5] {
        let dp = 1.0;
        let dvg = (vg(p + dp) - vg(p - dp)) / (2.0 * dp);
        let k_fd = (1.0 + vg(p)) / (1.0 / k_l - dvg);
        let k = henry_bulk(k_l, p, theta0, bunsen, p_sat, p0, gamma);
        assert!((k - k_fd).abs() < 1e-6 * k, "Henry bulk modulus at {p} Pa: {k} vs finite difference {k_fd}");
        // dissolution softens the mixture against free air that stays free
        assert!(
            k < henry_bulk(k_l, p, theta0, 0.0, p_sat, p0, gamma),
            "dissolving air must lower the bulk modulus at {p} Pa"
        );
    }
    let p_c = p0 * theta_tot / bunsen;
    assert_eq!(
        henry_bulk(k_l, 1.01 * p_c, theta0, bunsen, p_sat, p0, gamma),
        k_l,
        "above the critical pressure all air is dissolved"
    );
    for p in [2e5, 10e5, 50e5] {
        let a = henry_bulk(k_l, p, 1e-4, 0.0, p_sat, p0, 1.2);
        let b = mixture_bulk(k_l, p, 1e-4, p0, 1.2);
        assert!((a - b).abs() < 2e-4 * b, "free air without dissolution: Henry {a} vs Wylie {b} at {p} Pa");
    }
}
