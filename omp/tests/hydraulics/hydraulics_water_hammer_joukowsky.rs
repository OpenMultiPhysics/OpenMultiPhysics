//! Water hammer (example hyd_water_hammer): independent Korteweg wave speed, Darcy–Weisbach + valve
//! Kvs steady pre-closure velocity, Joukowsky pressure rise, and wave period.
//!
//! A valve (`Kvs = 100 m³/h`) at the end of an anchored steel pipe (`L = 100 m`, `D = 0.1 m`,
//! `ε = 15 µm`, `t_wall = 5 mm`, `E = 200 GPa`, `ν = 0.3`, water at 20 °C between 30 bar and
//! 29.8 bar) closes in 10 ms, much faster than `2L/a = 0.148 s`.
//! * Korteweg–Moens / Allievi wave speed `a = √((B/ρ)/(1 + (1 − ν²)·B·D/(E·t_wall))) ≈ 1348.9 m/s`,
//!   checked within 0.5 %, and MOC integer-reach adjusted speed `a_moc = L / (round(L/(a·Δt))·Δt) =
//!   1351.35 m/s` (`74` reaches at `Δt = 1 ms`), checked within 0.1 %;
//! * steady pre-closure velocity `v0 ≈ 1.077 m/s` solved independently from the Darcy–Weisbach +
//!   valve Kvs head-loss balance (checked within 2 %);
//! * Joukowsky (1898) pressure rise `Δp = ρ·a·v0` (checked independently of simulated `a, v0`
//!   within 2 % on the first peak — including ~0.7 % line-packing friction-head recovery — and
//!   4 % on the friction-damped rarefaction trough) and period `T = 4·L/a` within 1 %.

use crate::common::*;

fn colebrook(re: f64, rr: f64) -> f64 {
    let mut inv = 7.0_f64;
    for _ in 0..100 {
        inv = -2.0 * (rr / 3.7 + 2.51 * inv / re).log10();
    }
    1.0 / (inv * inv)
}

#[test]
fn water_hammer_joukowsky() {
    let p = demo_id("hyd_water_hammer");
    let r = run(&p, 0);
    let pout = channel(&r, "Pipe", "outlet pressure");
    let i0 = r.time.iter().position(|&t| t >= 0.09).unwrap();
    let (p0, v0) = (pout[i0], channel(&r, "Pipe", "velocity")[i0]);
    let a = last(&r, "Pipe", "wave speed");

    // Independent Korteweg wave speed for water at 20 °C, 29.9 bar in an anchored steel pipe
    let water = omp::hyd::fluid::fluid("Water").unwrap();
    let (t_w, p_avg) = (293.15, 2.99e6);
    let rho = water.rho(t_w, p_avg);
    let bulk = water.bulk(t_w, p_avg);
    let mu = water.mu(t_w);
    let (len, d, eps, e_wall, t_wall, nu) = (100.0, 0.1, 15.0e-6, 200.0e9, 0.005, 0.3);
    let c1 = 1.0 - nu * nu;
    let a_korteweg = (bulk / rho / (1.0 + c1 * bulk * d / (e_wall * t_wall))).sqrt();
    let n_reaches = (len / (a_korteweg * p.study.dt)).round();
    let a_moc = len / (n_reaches * p.study.dt);
    assert!(rel(a, a_moc) < 1e-3, "MOC wave speed {a:.2} m/s vs integer-reach {a_moc:.2} m/s ({n_reaches:.0} reaches)");
    assert!(rel(a, a_korteweg) < 0.005, "wave speed {a:.2} m/s vs Korteweg {a_korteweg:.2} m/s");

    // Independent steady pre-closure velocity from Darcy–Weisbach pipe friction + valve Kvs head loss:
    // Δp_tot = f(Re, ε/D)·(L/D)·½·ρ·v² + ρ·(A·v / Kvs)²·1.296e9 = (30.0 − 29.8) bar = 20 kPa
    let area = 0.25 * std::f64::consts::PI * d * d;
    let kvs = 100.0;
    let dp_tot = 2.0e4;
    let (mut lo, mut hi) = (0.01_f64, 10.0_f64);
    for _ in 0..100 {
        let v = 0.5 * (lo + hi);
        let re = rho * v * d / mu;
        let f = colebrook(re, eps / d);
        let dp_pipe = f * (len / d) * 0.5 * rho * v * v;
        let dp_valve = rho * (area * v / kvs).powi(2) * 1.296e9;
        if dp_pipe + dp_valve < dp_tot {
            lo = v;
        } else {
            hi = v;
        }
    }
    let v0_exact = 0.5 * (lo + hi);
    assert!(
        rel(v0, v0_exact) < 0.02,
        "steady pre-closure velocity {v0:.4} m/s vs Darcy–Weisbach + Kvs {v0_exact:.4} m/s"
    );

    // Independent Joukowsky pressure rise Δp = ρ·a·v0 and wave period T = 4L/a
    let dp_joukowsky = rho * a_korteweg * v0_exact;
    let pmax = pout.iter().cloned().fold(0.0, f64::max);
    assert!(
        rel(pmax - p0, dp_joukowsky) < 0.02,
        "rise {} Pa vs independent Joukowsky ρ·a·v0 = {dp_joukowsky:.1} Pa (v0_exact={v0_exact:.4}, a_korteweg={a_korteweg:.2})",
        pmax - p0
    );
    let pmin_after = pout.iter().zip(&r.time).filter(|(_, t)| **t > 0.2).map(|(p, _)| *p).fold(f64::INFINITY, f64::min);
    assert!(
        rel(p0 - pmin_after, dp_joukowsky) < 0.04,
        "reflected rarefaction lowers pressure by {} Pa vs {dp_joukowsky:.1} Pa",
        p0 - pmin_after
    );
    let t_period = period(&r.time, &pout, 0.12);
    let t_exact = 4.0 * len / a_korteweg;
    assert!(rel(t_period, t_exact) < 0.01, "period {t_period:.4} s vs 4L/a = {t_exact:.4} s");
}
