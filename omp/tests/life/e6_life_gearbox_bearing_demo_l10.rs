//! Example 'life_gearbox_bearing_l10': input bearing of a 4:1 gearbox at 1500 rpm under a three-step piecewise-linear
//! duty cycle (0.02 s transitions at 0.5, 1.5, 2.5 s to 800 / 1500 / 2000 N m output torque, scaled by 0.25 * 17.7366 N
//! per N m to radial load P). Exact integral of P(t)^3 over t in [0.5, 3.5] s gives P_m = 6998.35 N (step approximation
//! ignoring the 0.02 s ramps: 7016.6 N), L10 = (50000 / P_m)^3 = 364.69 Mrev = 4052.1 h at 1500 rpm. At 95 % reliability
//! a1 = [ln(1/0.95) / ln(1/0.9)]^(1/1.5) = 0.618854 and a_life = 1, so L10m = a1 a_life L10 = 225.69 Mrev = 2507.7 h.

use crate::common::*;
use crate::{metric, run_life};

#[test]
fn bearing_l10_from_the_load_history() {
    let res = run_life(&demo_id("life_gearbox_bearing_l10"));
    let m = "InputBearing";
    // exact cubic-mean load over the piecewise-linear duty cycle in [0.5, 3.5] s (including the 0.02 s transitions)
    let scale = 17.7366 * 0.25;
    let segs = [
        (0.50, 0.52, 0.0, 800.0),
        (0.52, 1.50, 800.0, 800.0),
        (1.50, 1.52, 800.0, 1500.0),
        (1.52, 2.50, 1500.0, 1500.0),
        (2.50, 2.52, 1500.0, 2000.0),
        (2.52, 3.50, 2000.0, 2000.0),
    ];
    let p3_int: f64 = segs
        .iter()
        .map(|&(t0, t1, a, b)| {
            let (pa, pb): (f64, f64) = (scale * a, scale * b);
            (t1 - t0) * 0.25 * (pa.powi(3) + pa * pa * pb + pa * pb * pb + pb.powi(3))
        })
        .sum();
    let pm_exact = (p3_int / 3.0).cbrt();
    let l10_exact = (50000.0 / pm_exact).powi(3);
    let l10h_exact = l10_exact * 1e6 / (1500.0 * 60.0);
    let a1_exact = ((1.0 / 0.95f64).ln() / (1.0 / 0.9f64).ln()).powf(1.0 / 1.5);
    let l10mh_exact = a1_exact * l10h_exact;

    let pm = metric(&res, m, "equivalent load");
    assert!(rel(pm, pm_exact) < 2e-3, "P_m {pm} N vs exact {pm_exact} N");
    let l10 = metric(&res, m, "L10");
    assert!(rel(l10, (50000.0f64 / pm).powi(3)) < 1e-6, "L10 {l10} Mrev");
    assert!(rel(l10, l10_exact) < 5e-3, "L10 {l10} Mrev vs exact {l10_exact} Mrev");
    assert!(rel(metric(&res, m, "mean speed"), 1500.0) < 1e-3);
    assert!((metric(&res, m, "a_life") - 1.0).abs() < 1e-12);
    let a1 = metric(&res, m, "a1");
    assert!(rel(a1, a1_exact) < 1e-5, "a1 {a1}");
    let l10h = metric(&res, m, "L10h");
    assert!(rel(l10h, l10h_exact) < 5e-3, "L10h {l10h} vs exact {l10h_exact}");
    let l10mh = metric(&res, m, "L10mh");
    assert!(rel(l10mh, l10mh_exact) < 5e-3, "L10mh {l10mh} vs exact {l10mh_exact}");
    // the damage of the 3 s window is revolutions / L10m (modified life)
    let revs = metric(&res, m, "revolutions in the run");
    let l10m = metric(&res, m, "L10m");
    assert!(rel(metric(&res, m, "damage"), revs / 1e6 / l10m) < 1e-6);
}
