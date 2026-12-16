//! Unsteady friction (example hyd_unsteady_friction): decay rate and period of a laminar water hammer against the
//! exact laminar line equations.
//!
//! For laminar flow the transmission-line propagation constant is (e.g. Wylie & Streeter, "Fluid Transients in
//! Systems", 1993, ch. 12; Zielke 1968)
//!   Γ(s) = (s/a) / √(1 − 2·I₁(z)/(z·I₀(z))),   z = R·√(s/ν),
//! and a reservoir – closed-valve line has its fundamental at Γ(s)·L = iπ/2. For the example (L = 20 m, R = 5 mm,
//! ν = 46 mm²/s, a = 1276.6 m/s of the characteristics grid) the root is s = −10.614 ± i·90.76 1/s (period 69.2 ms);
//! quasi-steady friction, Γ = √(s·(s + 32ν/D²))/a, gives s = −7.360 ± i·99.99 1/s (period 62.8 ms). The roots were
//! computed with complex Bessel series and Newton's method in an independent Python calculation,
//! where the MOC reproduced them within 2.3 % (Zielke, 20-term fit) and 2.2 % (quasi-steady) at 47 reaches; Trikha's
//! 3-term approximation gave −4.4 %. The decay rate is measured on the fundamental: the complex amplitude of every
//! full period of the valve pressure at the analytic frequency, fitted by a straight line in log scale.
//! Tolerances: 6 % for the decay rates (the 2 ms closure and the lumped valve node add to the grid error), 3 % for
//! the period.

use crate::common::*;

/// Decay rate [1/s] of the component of `y` at the angular frequency `w` between `t0` and `t1`.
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
        let amp = 2.0 / m as f64 * (re * re + im * im).sqrt();
        xs.push(t[k] + 0.5 * m as f64 * dt);
        ls.push(amp.ln());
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
fn unsteady_friction_laminar_decay() {
    let p = demo_id("hyd_unsteady_friction");
    let r = run(&p, 0);
    for name in ["QuasiSteady", "Zielke", "Trikha"] {
        let a = last(&r, name, "wave speed");
        assert!(rel(a, 1276.6) < 2e-3, "{name}: wave speed {a} m/s, the analytic roots assume 1276.6 m/s");
    }
    let (s_z, w_z) = (10.614, 90.76);
    let (s_q, w_q) = (7.360, 99.99);
    let pz = channel(&r, "Zielke", "outlet pressure");
    let pq = channel(&r, "QuasiSteady", "outlet pressure");
    let pt = channel(&r, "Trikha", "outlet pressure");
    let sig_z = fundamental_decay(&r.time, &pz, w_z, 0.08, 0.45);
    let sig_q = fundamental_decay(&r.time, &pq, w_q, 0.08, 0.45);
    let sig_t = fundamental_decay(&r.time, &pt, w_z, 0.08, 0.45);
    assert!(rel(sig_z, s_z) < 0.06, "Zielke decay {sig_z} 1/s vs analytic {s_z} 1/s");
    assert!(rel(sig_q, s_q) < 0.06, "quasi-steady decay {sig_q} 1/s vs analytic {s_q} 1/s");
    assert!(rel(sig_t, s_z) < 0.12, "Trikha decay {sig_t} 1/s vs analytic {s_z} 1/s");
    assert!(
        sig_z > 1.3 * sig_q,
        "unsteady friction must damp the laminar transient more than quasi-steady friction ({sig_z} vs {sig_q})"
    );
    let t_z = period(&r.time, &pz, 0.08);
    let t_q = period(&r.time, &pq, 0.08);
    assert!(
        rel(t_z, 2.0 * std::f64::consts::PI / w_z) < 0.03,
        "Zielke period {t_z} s vs {} s",
        2.0 * std::f64::consts::PI / w_z
    );
    assert!(rel(t_q, 4.0 * 20.0 / 1276.6) < 0.03, "quasi-steady period {t_q} s vs 4L/a");
}
