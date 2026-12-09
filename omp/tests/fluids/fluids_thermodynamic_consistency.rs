//! Thermodynamic consistency of the Helmholtz-energy derivatives of every fluid (Span 2000, Table 3.3):
//! c_p = (∂h/∂T)_p and w² = (∂p/∂ρ)_T + T/(ρ²·c_v)·(∂p/∂T)_ρ² by central finite differences, the
//! Clausius–Clapeyron equation dp_sat/dT = h_fg/(T·(1/ρ_v − 1/ρ_l)), and Maxwell's equal-area rule
//! ∫ p dv = p_sat·(v_v − v_l) along the isotherm between the coexisting volumes (above 0.6 T_c, where the
//! van-der-Waals loop is bounded enough for a 4000-point Simpson rule).

use omp::fluids::{ids, pure_fluid};

#[test]
fn helmholtz_derivatives_and_saturation_are_consistent() {
    for id in ids() {
        let f = pure_fluid(id).unwrap();
        // single phase: compressed liquid at 0.75 T_c (above the triple point of CO2), gas at 1.2 T_c and
        // 0.3 p_c, dense supercritical fluid
        let tl = (0.75 * f.tc).max(f.t_triple + 5.0);
        for (t, p) in [(tl, 1.5 * f.sat_t(tl).unwrap().p), (1.2 * f.tc, 0.3 * f.pc), (1.1 * f.tc, 1.5 * f.pc)] {
            let s = f.pt(p, t).unwrap();
            // central difference with dT = 1e-4·T: truncation dT²/6·c_p''/c_p (largest near the critical
            // point: measured 1e-6 at 1.1 T_c, 1.5 p_c) and rounding 1e-16·h/dT, below 1e-5
            let dt = 1e-4 * t;
            let cp = (f.pt(p, t + dt).unwrap().h - f.pt(p, t - dt).unwrap().h) / (2.0 * dt);
            assert!((cp / s.cp - 1.0).abs() < 1e-5, "{id} at {t} K {p} Pa: c_p {} vs dh/dT {cp}", s.cp);
            let dr = 1e-5 * s.rho;
            let dpdr = (f.p(t, s.rho + dr) - f.p(t, s.rho - dr)) / (2.0 * dr);
            let dpdt = (f.p(t + 1e-4 * t, s.rho) - f.p(t - 1e-4 * t, s.rho)) / (2e-4 * t);
            let w2 = dpdr + t / (s.rho * s.rho * s.cv) * dpdt * dpdt;
            assert!((w2.sqrt() / s.w - 1.0).abs() < 1e-5, "{id}: w {} vs finite differences {}", s.w, w2.sqrt());
        }
        for x in [0.75, 0.85, 0.95] {
            let t = (x * f.tc).max(f.t_triple + 5.0);
            let s = f.sat_t(t).unwrap();
            let (l, v) = (f.props_single(t, s.rho_l), f.props_single(t, s.rho_v));
            let dt = 1e-4 * t;
            let dpdt = (f.sat_t(t + dt).unwrap().p - f.sat_t(t - dt).unwrap().p) / (2.0 * dt);
            let cc = (v.h - l.h) / (t * (1.0 / s.rho_v - 1.0 / s.rho_l));
            assert!((dpdt / cc - 1.0).abs() < 1e-6, "{id} at {x} T_c: dp/dT {dpdt} vs Clausius–Clapeyron {cc}");
            // equal area in v: Simpson over ln v (the vapor end spans decades at low T); the saturation
            // solver converges the Gibbs energies to ~1e-12, the quadrature error is ~1e-11
            let (a, b) = ((1.0 / s.rho_l).ln(), (1.0 / s.rho_v).ln());
            let n = 4000;
            let h = (b - a) / n as f64;
            let g = |u: f64| f.p(t, (-u).exp()) * u.exp();
            let mut sum = g(a) + g(b);
            for k in 1..n {
                sum += g(a + k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
            }
            let area = sum * h / 3.0;
            let rect = s.p * ((1.0 / s.rho_v) - (1.0 / s.rho_l));
            assert!((area / rect - 1.0).abs() < 1e-8, "{id} at {x} T_c: ∫p dv {area} vs p_sat Δv {rect}");
        }
    }
}
