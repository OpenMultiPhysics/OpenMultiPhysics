//! Implicit (backward-Euler, Newton with the exact `σT⁴` tangent) transient of an S2S enclosure: two parallel
//! plates (`F_12 = 1`, `ε = 0.9`, `A = 1 m²`, `C = 500 J/K` each) started at 410 K and 390 K in a closed enclosure.
//!
//! * Energy: with no external heat the total `C ΣT` is conserved exactly by the scheme (the network heat flows are
//!   antisymmetric): to 1e-9 K.
//! * Rate: `d(T_1 − T_2)/dt = −2Q_12/C` with `Q_12 = Kσ(T_1⁴ − T_2⁴) = Kσ(4T_m³Δ + T_mΔ³)`, `T_m = 400 K` conserved,
//!   `K = A/(2/ε − 1) = 0.81818 m²`: the temperature difference decays with `τ = C/(8KσT_m³) = 21.05 s` (the cubic term
//!   changes the rate by `Δ²/(4T_m²) = 6e-4`). After `t = τ` the difference is `20/e`. Backward Euler with `dt = 0.05 s`
//!   lags by about `dt/(2τ) = 0.12 %`; tolerance 1 %.
//! * End state: both plates reach 400 K.

use crate::common::assert_abs_below;
use omp::radiation::*;
use omp::thermal_net::SIGMA;

#[test]
fn s2s_transient_relaxes_with_the_linearised_time_constant() {
    let vf = ViewFactors { n: 2, area: vec![1.0, 1.0], f: vec![0.0, 1.0, 1.0, 0.0], f_env: vec![0.0; 2], rays: 0 };
    let eps = 0.9;
    let enc = Enclosure::new(&vf, &[eps, eps]).unwrap();
    let k = 1.0 / (2.0 / eps - 1.0);
    assert_abs_below(enc.k[1], k, 1e-12, "exchange area");
    let c = [500.0, 500.0];
    let tm: f64 = 400.0;
    let tau = c[0] / (8.0 * k * SIGMA * tm.powi(3));
    let dt = 0.05;
    let mut t = vec![410.0, 390.0];
    let mut time = 0.0;
    let mut d_at_tau = None;
    while time < 12.0 * tau {
        let prev = t.clone();
        let (tn, _, it) = enc.solve_nodal(&prev, &c, dt, &[0.0; 2], &[None, None], 293.15).unwrap();
        assert!(it < 20, "Newton iterations {it}");
        t = tn;
        time += dt;
        let sum = c[0] * t[0] + c[1] * t[1];
        assert_abs_below(sum, 500.0 * 800.0, 1e-6, &format!("energy at t = {time}"));
        if d_at_tau.is_none() && time >= tau {
            d_at_tau = Some((t[0] - t[1], time));
        }
    }
    let (d, tt) = d_at_tau.unwrap();
    let expect = 20.0 * (-tt / tau).exp();
    assert!((d - expect).abs() < 0.01 * expect, "difference at t = {tt}: {d} vs {expect} (τ = {tau})");
    assert!((t[0] - 400.0).abs() < 1e-3 && (t[1] - 400.0).abs() < 1e-3, "end state {t:?}");
}
