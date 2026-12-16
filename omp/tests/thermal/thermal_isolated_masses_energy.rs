//! Two isolated thermal masses exchanging heat through a bar conserve energy: C1 = 100 J/K at 400 K and C2 = 300 J/K at
//! 300 K joined by a conduction k·A/L (k = 200 W/(m·K), A = 1e-4 m², L = 0.1 m, G = 0.2 W/K), τ = C1·C2/((C1 + C2)·G) =
//! 375 s. After 4000 s (10.7 τ, dt = 1 s) both masses sit at the energy-weighted mean
//! (C1·T1 + C2·T2)/(C1 + C2) = 325 K, to 0.05 K.

use crate::common::*;

#[test]
fn thermal_isolated_masses_conserve_energy() {
    let mut b = B::new("two", "");
    let m1 = b.add("th_mass", "Hot", 0.0, 0.0, &[("c", n(100.0)), ("T0", n(400.0))]);
    let m2 = b.add("th_mass", "Cold", 300.0, 0.0, &[("c", n(300.0)), ("T0", n(300.0))]);
    let k = b.add(
        "th_conduction",
        "Bar",
        150.0,
        0.0,
        &[("mode", ch("Geometry (k·A / L)")), ("k", n(200.0)), ("area", n(1e-4)), ("length", n(0.1))],
    );
    b.con(k, "a", m1, "node");
    b.con(k, "b", m2, "node");
    let mut p = b.p;
    // G = 0.2 W/K, τ = C1·C2/((C1 + C2)·G) = 375 s
    p.study.t_end = 4000.0;
    p.study.dt = 1.0;
    p.study.out_dt = 10.0;
    let r = run(&p, 0);
    let (t1, t2) = (last(&r, "Hot", "temperature"), last(&r, "Cold", "temperature"));
    let mix = (100.0 * 400.0 + 300.0 * 300.0) / 400.0;
    assert!((t1 - mix).abs() < 0.05 && (t2 - mix).abs() < 0.05, "{t1} {t2} vs {mix}");
}
