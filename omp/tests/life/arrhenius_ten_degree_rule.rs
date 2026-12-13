//! Arrhenius aging against the 10 K rule. The activation energy for which the life halves exactly between 100 C and 110 C is
//! Ea = kB ln2 / (1/373.15 - 1/383.15) = 0.853986 eV; with 1.0 eV the life ratio per 10 K at 100 C is 2.25165. The rule
//! L = L_ref 2^((T_ref - T)/10) halves the life per 10 K by definition. Aging damage D = integral dt / L: constant temperature
//! gives t/L, two equal halves at T1 and T2 give t/2 (1/L1 + 1/L2).

use crate::common::*;
use omp::life::thermal::*;

#[test]
fn arrhenius_matches_the_ten_kelvin_rule_at_the_matched_activation_energy() {
    let ea = ea_for_halving(373.15, 10.0);
    assert!(rel(ea, 0.8539857537728882) < 1e-9, "{ea}");
    let l = |t: f64| arrhenius_life(20000.0, 373.15, t, ea);
    assert!(rel(l(373.15 + 10.0), 10000.0) < 1e-12);
    assert!(rel(l(373.15) / l(383.15), 2.0) < 1e-12);
    // the two laws agree within a few percent over +-20 K around the matching point
    for dt in [-20.0, -10.0, 10.0, 20.0] {
        let a = l(373.15 + dt);
        let r = ten_degree_life(20000.0, 373.15, 373.15 + dt, 10.0);
        assert!(rel(a, r) < 0.15, "{dt}: Arrhenius {a}, rule {r}");
    }
    // 10 K rule exactly
    assert!(rel(ten_degree_life(20000.0, 378.15, 388.15, 10.0), 10000.0) < 1e-12);
    assert!(rel(ten_degree_life(20000.0, 378.15, 368.15, 10.0), 40000.0) < 1e-12);
    // 1 eV: factor 2.25165 per 10 K
    let f = arrhenius_life(1.0, 373.15, 373.15, 1.0) / arrhenius_life(1.0, 373.15, 383.15, 1.0);
    assert!(rel(f, 2.2516455227396195) < 1e-9, "{f}");
}

#[test]
fn aging_damage_of_temperature_histories() {
    let life = |t: f64| 3600.0 * ten_degree_life(1000.0, 373.15, t, 10.0);
    // constant 383.15 K for 1 h: L = 500 h
    let t: Vec<f64> = (0..=36).map(|i| 100.0 * i as f64).collect();
    let (d, cum) = aging_damage(&t, &vec![383.15; t.len()], life);
    assert!(rel(d, 1.0 / 500.0) < 1e-12, "{d}");
    assert!(rel(cum[18], 0.5 / 500.0) < 1e-12);
    // half the time at 373.15 K (1000 h), half at 383.15 K (500 h)
    let mut temp = vec![373.15; 19];
    temp.extend(vec![383.15; 18]);
    let (d2, _) = aging_damage(&t, &temp, life);
    // the step between samples 18 and 19 is a trapezoid of the two rates
    let r1 = 1.0 / life(373.15);
    let r2 = 1.0 / life(383.15);
    let exact = r1 * 1800.0 + 0.5 * (r1 + r2) * 100.0 + r2 * 1700.0;
    assert!(rel(d2, exact) < 1e-12, "{d2} vs {exact}");
}
