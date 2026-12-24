//! Two coupled heat capacities: the transient follows the closed form of the 2 × 2 linear system, with the two
//! eigen time constants of the network.
//!
//! Node 1 (Thermal Mass defined by mass × specific heat, 0.1 kg · 500 J/(kg·K) = C1 = 50 J/K) is fed P = 10 W and
//! connected to ambient (300 K) by R1 = 1 K/W (G1 = 1 W/K) and to node 2 (C2 = 200 J/K) by a Conduction of geometry
//! k·A/L = 100 · 2e-4 / 0.01 = G12 = 2 W/K. With x = T − T_amb:
//!   C1·x1' = P − G1·x1 − G12·(x1 − x2),   C2·x2' = G12·(x1 − x2),
//! i.e. x' = A·x + b, A = [[−(G1 + G12)/C1, G12/C1], [G12/C2, −G12/C2]] = [[−0.06, 0.04], [0.01, −0.01]],
//! b = [P/C1, 0]. Eigenvalues λ = tr/2 ± sqrt(tr²/4 − det) = −0.0670155 and −0.0029845 1/s (time constants 14.92 s and
//! 335.1 s), steady state x1 = x2 = P/G1 = 10 K (all the heat leaves through G1). The test builds
//! x(t) = x_ss + Σ c_i·v_i·exp(λ_i·t) with the eigenvectors v = [A12, λ − A11] and c from x(0) = 0.
//! * The whole trajectory (t = 0 … 1500 s, 4.5 slow time constants) is compared with the closed form to 0.03 K.
//!   Backward Euler at dt = 0.05 s has an amplitude error of about (|λ_fast|·dt/2)·e^−1·|c·v| ≈ 6e-3 K for the
//!   fast mode (less for the slow one), so the tolerance is 5 times that, 0.3 % of the 10 K rise.
//! * The slow time constant is read from the late tail (the fast mode has decayed to < 1e-17): the decay rate of
//!   x_ss − x2 between t = 900 s and t = 1400 s equals |λ_slow| to 0.5 % (backward Euler bias ≈ 8e-5).

use crate::common::*;

/// Closed-form (x1, x2) of the two-node system with x(0) = 0.
fn exact(t: f64, c1: f64, c2: f64, g1: f64, g12: f64, p: f64) -> (f64, f64) {
    let (a11, a12, a21, a22) = (-(g1 + g12) / c1, g12 / c1, g12 / c2, -g12 / c2);
    let (tr, det) = (a11 + a22, a11 * a22 - a12 * a21);
    let disc = (tr * tr / 4.0 - det).sqrt();
    let (l1, l2) = (tr / 2.0 - disc, tr / 2.0 + disc);
    let (v1, v2) = ((a12, l1 - a11), (a12, l2 - a11));
    let xss = p / g1;
    // c1·v1 + c2·v2 = −x_ss·[1, 1]
    let d = v1.0 * v2.1 - v2.0 * v1.1;
    let (y0x, y0y) = (-xss, -xss);
    let (k1, k2) = ((y0x * v2.1 - v2.0 * y0y) / d, (v1.0 * y0y - y0x * v1.1) / d);
    let (e1, e2) = ((l1 * t).exp(), (l2 * t).exp());
    (xss + k1 * v1.0 * e1 + k2 * v2.0 * e2, xss + k1 * v1.1 * e1 + k2 * v2.1 * e2)
}

#[test]
fn thermal_two_node_eigenmodes() {
    let (c1, c2, g1, g12, pw, ta) = (50.0, 200.0, 1.0, 2.0, 10.0, 300.0);
    let mut b = B::new("two nodes", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", f(FnSpec::Const { v: pw }))]);
    let m1 = b.add(
        "th_mass",
        "M1",
        150.0,
        0.0,
        &[("mode", ch("Mass × specific heat")), ("m", n(0.1)), ("cp", n(500.0)), ("T0", n(ta))],
    );
    let k12 = b.add(
        "th_conduction",
        "K12",
        300.0,
        0.0,
        &[("mode", ch("Geometry (k·A / L)")), ("k", n(100.0)), ("area", n(2e-4)), ("length", n(0.01))],
    );
    let m2 = b.add("th_mass", "M2", 450.0, 0.0, &[("c", n(c2)), ("T0", n(ta))]);
    let r1 = b.add("th_conduction", "R1", 150.0, 120.0, &[("mode", ch("Thermal resistance")), ("r", n(1.0 / g1))]);
    let amb = b.add("th_temperature", "Amb", 150.0, 240.0, &[("T", f(FnSpec::Const { v: ta }))]);
    b.con(q, "node", m1, "node");
    b.con(k12, "a", m1, "node");
    b.con(k12, "b", m2, "node");
    b.con(r1, "a", m1, "node");
    b.con(r1, "b", amb, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1500.0;
    p.study.dt = 0.05;
    p.study.out_dt = 1.0;
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    let (t1, t2) = (channel(&r, "M1", "temperature"), channel(&r, "M2", "temperature"));
    for i in 0..r.time.len() {
        let (x1, x2) = exact(r.time[i], c1, c2, g1, g12, pw);
        assert_abs_below(
            t1[i] - ta,
            x1,
            0.03,
            &format!("t = {}: node 1 temperature rise above ambient [K]", r.time[i]),
        );
        assert_abs_below(
            t2[i] - ta,
            x2,
            0.03,
            &format!("t = {}: node 2 temperature rise above ambient [K]", r.time[i]),
        );
    }
    // slow eigenvalue from the tail
    let (a11, a12, a21, a22) = (-(g1 + g12) / c1, g12 / c1, g12 / c2, -g12 / c2);
    let (tr, det) = (a11 + a22, a11 * a22 - a12 * a21);
    let l_slow = tr / 2.0 + (tr * tr / 4.0 - det).sqrt();
    let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-6).unwrap();
    let (i0, i1) = (at(900.0), at(1400.0));
    let (d0, d1) = (ta + pw / g1 - t2[i0], ta + pw / g1 - t2[i1]);
    let rate = (d1 / d0).ln() / (r.time[i1] - r.time[i0]);
    assert_rel_below(rate, l_slow, 5e-3, "decay rate [1/s] vs slow eigenvalue");
}
