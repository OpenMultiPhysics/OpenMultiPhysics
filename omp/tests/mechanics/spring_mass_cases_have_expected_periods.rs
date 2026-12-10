//! Spring-mass oscillator periods: distinguishes exact undamped period T_u = 2*pi*sqrt(m/k)
//! from exact damped natural period T_d = 2*pi / sqrt(k/m - (c/(2m))^2) using linearly interpolated
//! crossings of the exact static equilibrium z_eq = -l0 - m*g/k (eliminating sample-mean bias on
//! decaying oscillations).
//!
//! Checked on all three demo cases (m = 10 kg, c = 20 N*s/m, k = 2000/5000/15000 N/m:
//! T_d = 0.44540 / 0.28127 / 0.16229 s), an undamped variant (c = 0: T_u = 0.44429 s), and a
//! strongly damped variant (k = 2000 N/m, c = 100 N*s/m, zeta = 0.3536: T_d = 0.47496 s, +6.90%
//! above T_u), all within 0.5% (Euler implicit dt = 1 ms, out_dt = 5 ms).

use crate::common::*;

fn period_about(t: &[f64], y: &[f64], t0: f64, level: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().copied().zip(y.iter().copied()).filter(|(ti, _)| *ti > t0).collect();
    let cross: Vec<f64> = pts
        .windows(2)
        .filter(|w| (w[0].1 - level) * (w[1].1 - level) < 0.0)
        .map(|w| w[0].0 + (w[1].0 - w[0].0) * (level - w[0].1) / (w[1].1 - w[0].1))
        .collect();
    assert!(cross.len() >= 3, "too few equilibrium crossings ({})", cross.len());
    2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64
}

fn set_damping(p: &mut Project, c: f64) {
    let prm = p.cases.params.iter_mut().find(|prm| prm.name == "c").expect("case parameter c");
    for v in &mut prm.values {
        *v = c;
    }
}

#[test]
fn spring_mass_cases_have_expected_periods() {
    let p = demo("Spring-mass");
    let (m, c_demo, l0) = (10.0_f64, 20.0_f64, 0.5_f64);
    let g = p.study.gravity[2].abs();

    // 1. All three damped demo cases against exact damped natural period T_d
    for (case, k) in [(0usize, 2000.0_f64), (1, 5000.0), (2, 15000.0)] {
        let r = run(&p, case);
        let z = channel(&r, "Mass", "position z");
        let z_eq = -l0 - m * g / k;
        let per = period_about(&r.time, &z, 0.6, z_eq);
        let wd = (k / m - (c_demo / (2.0 * m)).powi(2)).sqrt();
        let t_d = std::f64::consts::TAU / wd;
        assert!(
            rel(per, t_d) < 5e-3,
            "damped case {case} (k={k}, c={c_demo}): period {per:.6} s vs exact T_d {t_d:.6} s (limit 0.5%)"
        );
    }

    // 2. Undamped variant (c = 0, k = 2000 N/m) against exact undamped period T_u = 2*pi*sqrt(m/k)
    let mut p_undamp = p.clone();
    set_damping(&mut p_undamp, 0.0);
    let r_u = run(&p_undamp, 0);
    let z_u = channel(&r_u, "Mass", "position z");
    let z_eq_0 = -l0 - m * g / 2000.0;
    let per_u = period_about(&r_u.time, &z_u, 0.6, z_eq_0);
    let t_u = std::f64::consts::TAU * (m / 2000.0_f64).sqrt();
    assert!(
        rel(per_u, t_u) < 5e-3,
        "undamped (k=2000, c=0): period {per_u:.6} s vs exact T_u {t_u:.6} s (limit 0.5%)"
    );

    // 3. Strongly damped variant (c = 100 N*s/m, k = 2000 N/m, zeta = 0.3536): T_d exceeds T_u by +6.90%
    let mut p_heavy = p.clone();
    set_damping(&mut p_heavy, 100.0);
    let r_h = run(&p_heavy, 0);
    let z_h = channel(&r_h, "Mass", "position z");
    let per_h = period_about(&r_h.time, &z_h, 0.6, z_eq_0);
    let t_d_heavy = std::f64::consts::TAU / (2000.0 / m - (100.0 / (2.0 * m)).powi(2)).sqrt();
    assert!(
        rel(per_h, t_d_heavy) < 5e-3,
        "strongly damped (k=2000, c=100): period {per_h:.6} s vs exact T_d {t_d_heavy:.6} s (limit 0.5%)"
    );
    assert!(
        rel(per_h, t_u) > 0.05,
        "damped period {per_h:.6} s must clearly separate from undamped T_u {t_u:.6} s (+6.9% theoretical shift)"
    );
}
