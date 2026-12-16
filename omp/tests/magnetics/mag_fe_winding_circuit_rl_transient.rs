//! Finite-element winding on a voltage source: an N = 100-turn stranded winding whose go and return conductors are
//! the inner (10..20 mm) and outer (50..60 mm) conductors of a 1 m long coaxial line, in series with r_dc = 1 Ohm,
//! stepped to 10 V. Uniform currents in the two conductors give the inductance per turn
//!   L1 = mu0 h/(2 pi) [ ln(r2i/r1o) + Li(r1i,r1o) + Lo(r2i,r2o) ],
//!   Li(a,b) = a^4/(b^2-a^2)^2 ln(b/a) + (b^2-3a^2)/(4(b^2-a^2)),   Lo(a,b) = b^4/(b^2-a^2)^2 ln(b/a) + (a^2-3b^2)/(4(b^2-a^2)),
//! so L = N^2 L1 = 2.286 mH, tau = L/R = 2.286 ms. Checked: the FE inductance and flux linkage Psi = L i, the stored
//! energy 1/2 Psi i, the terminal voltage V = R i + back-EMF, the current against the implicit-Euler recursion
//!   i_n = (V dt + L i_{n-1}) / (L + R dt)
//! of the closed-form L, the first-order convergence of i(t) toward (V/R)(1 - exp(-t/tau)) with dt and dt/2, the
//! energy balance sum(V i dt) = sum(R i^2 dt) + W_stored + O(dt) (the right-rectangle sums of an implicit-Euler step
//! leave the positive residual sum(1/2 dPsi di)), and reversed polarity (a linear problem: the response is mirrored).
//!
//! Tolerances: the Tri6 mesh of 8 mm reproduces the closed-form inductance within 0.3% (0.1% measured), so the current
//! follows the recursion within 0.3% of V/R; the energy residual is positive and first order, so its ratio between dt
//! and dt/2 lies in 1.6..2.4; the mirrored run differs only by linear-solver noise (1e-7 of V/R).

use crate::common::*;
use omp::mag::MU0;

const V: f64 = 10.0;
const R: f64 = 1.0;
const N_TURNS: f64 = 100.0;
const H: f64 = 1.0;
const R1I: f64 = 0.010;
const R1O: f64 = 0.020;
const R2I: f64 = 0.050;
const R2O: f64 = 0.060;

fn inductance() -> f64 {
    let li = |a: f64, b: f64| {
        let d = b * b - a * a;
        a.powi(4) / (d * d) * (b / a).ln() + (b * b - 3.0 * a * a) / (4.0 * d)
    };
    let lo = |a: f64, b: f64| {
        let d = b * b - a * a;
        b.powi(4) / (d * d) * (b / a).ln() + (a * a - 3.0 * b * b) / (4.0 * d)
    };
    N_TURNS * N_TURNS * MU0 * H / (2.0 * std::f64::consts::PI) * ((R2I / R1O).ln() + li(R1I, R1O) + lo(R2I, R2O))
}

/// Residual (E_in - E_R - W) / E_in with right-rectangle sums on the samples of an implicit-Euler run.
fn energy_residual(r: &CaseResult) -> f64 {
    let t = &r.time;
    let (v, i) = (channel(r, "Supply", "voltage"), channel(r, "Supply", "current"));
    let loss = channel(r, "Coax", "copper loss");
    let (mut e_in, mut e_r) = (0.0, 0.0);
    for k in 1..t.len() {
        let dt = t[k] - t[k - 1];
        e_in += v[k] * i[k] * dt;
        e_r += loss[k] * dt;
    }
    let w = last(r, "Cable", "stored energy");
    (e_in - e_r - w) / e_in
}

fn with_dt(p: &Project, dt: f64) -> Project {
    let mut q = p.clone();
    q.study.dt = dt;
    q.study.out_dt = dt;
    q
}

#[test]
fn fe_winding_on_voltage_source_follows_rl_step_response() {
    let p = demo_id("mag_winding_rl_circuit_2d");
    let l = inductance();
    let tau = l / R;
    let dt = p.study.dt;
    let r1 = run(&p, 0);
    let t = &r1.time;
    let n = t.len();
    let i1 = channel(&r1, "Coax", "current");
    let psi = channel(&r1, "Coax", "flux linkage Ψ");
    let emf = channel(&r1, "Coax", "back-EMF");
    let vt = channel(&r1, "Coax", "voltage");
    let w = channel(&r1, "Cable", "stored energy");

    assert_rel_close(last(&r1, "Coax", "inductance L"), l, 0.003, "FE inductance N^2 L1");
    // Implicit-Euler recursion of the closed-form L.
    let mut i_be = 0.0;
    for k in 1..n {
        i_be = (V * dt + l * i_be) / (l + R * dt);
        assert!((i1[k] - i_be).abs() < 0.003 * V / R, "t = {}: i = {} A vs recursion {i_be} A", t[k], i1[k]);
    }
    for k in 1..n {
        assert_rel_close(psi[k], l * i1[k], 0.003, "flux linkage Psi = L i");
        assert!(
            (w[k] - 0.5 * psi[k] * i1[k]).abs() < 1e-6 * w[k].abs() + 1e-12,
            "t = {}: stored energy {} vs Psi i / 2 = {}",
            t[k],
            w[k],
            0.5 * psi[k] * i1[k]
        );
        assert!(
            (vt[k] - (R * i1[k] + emf[k])).abs() < 1e-6 * V,
            "t = {}: V = {} vs R i + emf = {}",
            t[k],
            vt[k],
            R * i1[k] + emf[k]
        );
    }

    // First-order convergence toward the continuous response, and the energy residual.
    let r2 = run(&with_dt(&p, 0.5 * dt), 0);
    let cont = |t: f64| V / R * (1.0 - (-t / tau).exp());
    let err = |r: &CaseResult| {
        let (tt, ii) = (&r.time, channel(r, "Coax", "current"));
        (0..tt.len()).map(|k| (ii[k] - cont(tt[k])).abs()).fold(0.0, f64::max)
    };
    let (e1, e2) = (err(&r1), err(&r2));
    assert!(e1 / e2 > 1.6 && e1 / e2 < 2.4, "current error must fall about 2x with dt/2: {e1} A -> {e2} A");
    let (res1, res2) = (energy_residual(&r1), energy_residual(&r2));
    assert!(
        res1 > 0.0 && res2 > 0.0 && res1 < 0.12,
        "energy residual (implicit Euler) must be small and positive: {res1}, {res2}"
    );
    assert!(res1 / res2 > 1.6 && res1 / res2 < 2.4, "energy residual must fall about 2x with dt/2: {res1} -> {res2}");

    // Reversed polarity.
    let mut rev = p.clone();
    let sup = rev.components.iter().find(|c| c.name == "Supply").unwrap().id;
    rev.set(sup, "fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: -V }));
    let rr = run(&rev, 0);
    let (ir, fr) = (channel(&rr, "Coax", "current"), channel(&rr, "Coax", "flux linkage Ψ"));
    for k in 0..n {
        assert!((ir[k] + i1[k]).abs() < 1e-7 * V / R, "t = {}: reversed current {} vs {}", t[k], ir[k], -i1[k]);
        assert!((fr[k] + psi[k]).abs() < 1e-7 * psi[n - 1].abs(), "t = {}: reversed flux linkage", t[k]);
    }
}
