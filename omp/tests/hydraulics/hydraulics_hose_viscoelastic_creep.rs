//! Hydraulic hose (example hyd_hose_viscoelastic): wave speed from the volumetric expansion and the damping and
//! period of a Kelvin–Voigt viscoelastic wall against the line equations.
//!
//! Wave speed of a hose (Wylie & Streeter 1993, §1.6, with the wall compliance (1/A)·dA/dp = C'/A from the hose's
//! volumetric expansion C' per length and pressure): a = 1/√(ρ·(1/B + C'/A)). The model's wave speed is that value
//! rounded to an integer number of reaches (here 53, +0.9 %).
//! Line equations of the viscoelastic hose (Covas et al. 2004, J. Hydraul. Res. 42(5): Kelvin–Voigt retarded strain;
//! laminar quasi-steady friction): Γ² = s·(s + 32ν/D²)·(1/a² + ρ·r·χ/(1 + s·τ)), χ = C'/A, with Γ·L = iπ/2 for the
//! reservoir – closed-valve line: elastic (r = 0) s = −7.360 ± i·58.82 1/s, viscoelastic (r = 0.3, τ = 5 ms)
//! s = −8.903 ± i·51.95 1/s, for a = 377.36 m/s, ν = 46 mm²/s, L = 10 m, D = 10 mm (roots of the line equation found with Newton's method in
//! an independent Python calculation, which reproduced them with the same scheme within 0.3 % at 53 reaches and
//! converges at first order). Tolerances 5 % on the decay rates, 2 % on the periods.
//! The period is read from the zero crossings of the valve pressure about the pressure at which the line comes to rest,
//! the reservoir pressure (the valve is closed, so the friction drop is gone), not about the mean of the window: the
//! window starts in a 10 – 16 kPa swing and the viscoelastic hose decays to a few hundred Pa within it, so the window
//! mean sits 0.36 kPa below the rest pressure and the late crossings of the mean are spurious (116 ms instead of 121 ms
//! from a half period that scatters between 51 and 78 ms). About the rest pressure the periods are 0.4 % (viscoelastic)
//! and 0.7 % (elastic) from the roots, within the first-order accuracy of the scheme at 53 reaches.

use crate::common::*;
use omp::hyd::fluid::fluid;

/// Period [s] from the zero crossings of `y − level` in `t0 < t ≤ t1` (linear interpolation, needs at least 3 crossings).
fn period_about(t: &[f64], y: &[f64], level: f64, t0: f64, t1: f64) -> f64 {
    let cross: Vec<f64> = (0..t.len() - 1)
        .filter(|&i| t[i] > t0 && t[i + 1] <= t1 && (y[i] - level) * (y[i + 1] - level) < 0.0)
        .map(|i| t[i] + (t[i + 1] - t[i]) * (level - y[i]) / (y[i + 1] - y[i]))
        .collect();
    assert!(cross.len() >= 3, "too few oscillations");
    2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64
}

fn fundamental_decay(t: &[f64], y: &[f64], w: f64, t0: f64, t1: f64) -> f64 {
    let dt = t[1] - t[0];
    let m = (2.0 * std::f64::consts::PI / w / dt).round() as usize;
    let i0 = t.iter().position(|&x| x >= t0).unwrap();
    let (mut xs, mut ls) = (vec![], vec![]);
    let mut k = i0;
    while k + m < t.len() && t[k + m] <= t1 {
        let seg = k..k + m;
        let mean = y[seg.clone()].iter().sum::<f64>() / m as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for j in seg {
            re += (y[j] - mean) * (w * t[j]).cos();
            im -= (y[j] - mean) * (w * t[j]).sin();
        }
        xs.push(t[k] + 0.5 * m as f64 * dt);
        ls.push((2.0 / m as f64 * (re * re + im * im).sqrt()).ln());
        k += m;
    }
    assert!(xs.len() >= 3, "too few periods");
    let n = xs.len() as f64;
    let (mx, ml) = (xs.iter().sum::<f64>() / n, ls.iter().sum::<f64>() / n);
    let sxy: f64 = xs.iter().zip(&ls).map(|(x, l)| (x - mx) * (l - ml)).sum();
    let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    -sxy / sxx
}

#[test]
fn hose_viscoelastic_creep() {
    // hose wave speed from the liquid properties at the reservoir state
    let oil = fluid("Hydraulic oil ISO VG 46").unwrap();
    let (t, p) = (313.15, 50e5);
    let area = std::f64::consts::PI * 0.01 * 0.01 / 4.0;
    let a_hose = 1.0 / (oil.rho(t, p) * (1.0 / oil.bulk(t, p) + 0.06e-6 / 1e5 / area)).sqrt();
    assert!(rel(a_hose, 374.06) < 2e-3, "hose formula {a_hose} m/s");

    let r = run(&demo_id("hyd_hose_viscoelastic"), 0);
    for name in ["ElasticHose", "ViscoelasticHose"] {
        let a = last(&r, name, "wave speed");
        assert!(rel(a, a_hose) < 0.015, "{name}: wave speed {a} m/s vs {a_hose} m/s");
        assert!(rel(a, 377.36) < 2e-3, "{name}: wave speed {a} m/s, the analytic roots assume 377.36 m/s");
    }
    let pe = channel(&r, "ElasticHose", "outlet pressure");
    let pv = channel(&r, "ViscoelasticHose", "outlet pressure");
    let (s_e, w_e) = (7.360, 58.82);
    let (s_v, w_v) = (8.903, 51.95);
    let sig_e = fundamental_decay(&r.time, &pe, w_e, 0.1, 0.65);
    let sig_v = fundamental_decay(&r.time, &pv, w_v, 0.1, 0.65);
    assert!(rel(sig_e, s_e) < 0.05, "elastic hose decay {sig_e} 1/s vs {s_e} 1/s");
    assert!(rel(sig_v, s_v) < 0.05, "viscoelastic hose decay {sig_v} 1/s vs {s_v} 1/s");
    let two_pi = 2.0 * std::f64::consts::PI;
    let p_rest = 50e5;
    let (t_e, t_v) = (period_about(&r.time, &pe, p_rest, 0.1, 0.65), period_about(&r.time, &pv, p_rest, 0.1, 0.65));
    assert!(rel(t_e, two_pi / w_e) < 0.02, "elastic period {t_e} s vs {} s", two_pi / w_e);
    assert!(rel(t_v, two_pi / w_v) < 0.02, "viscoelastic period {t_v} s vs {} s", two_pi / w_v);
    // the creep volume follows the pressure: positive while the valve pressure is above the initial line pressure
    let creep = channel(&r, "ViscoelasticHose", "creep volume");
    assert!(creep.iter().cloned().fold(0.0, f64::max) > 0.0, "no creep");
}
