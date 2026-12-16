//! Rayleigh damping in transient runs: a steel cantilever (first bending mode ω1) is loaded slowly
//! at its tip, held, and released; the free decay of the tip has the modal damping ratio
//! ζ1 = β·ω1/2 (stiffness-proportional β) or ζ1 = α/(2·ω1) (mass-proportional α), measured from
//! the exponential envelope of the oscillation peaks. Checked with the default integrator
//! (Euler implicit, linearized: its own numerical damping ω·h/2 is added to the reference) and HHT.

use crate::common::*;

/// ζ from a least-squares fit of ln|peak| versus time (slope −ζ·ω) of the oscillation after t0.
fn decay_ratio(t: &[f64], y: &[f64], t0: f64, omega: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().cloned().zip(y.iter().cloned()).filter(|(t, _)| *t > t0).collect();
    let mut peaks = vec![];
    for w in pts.windows(3) {
        let (a, b, c) = (w[0].1.abs(), w[1].1.abs(), w[2].1.abs());
        if b > a && b >= c && (w[1].1 * w[0].1 > 0.0) {
            peaks.push((w[1].0, b.ln()));
        }
    }
    assert!(peaks.len() >= 8, "too few peaks ({})", peaks.len());
    let n = peaks.len() as f64;
    let (mx, my) = (peaks.iter().map(|p| p.0).sum::<f64>() / n, peaks.iter().map(|p| p.1).sum::<f64>() / n);
    let slope = peaks.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>()
        / peaks.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    -slope / omega
}

fn run_decay(alpha: f64, beta: f64, integrator: Integrator, dt: f64) -> CaseResult {
    let mut bld = B::new("cantilever", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("wy", n(0.02)),
            ("wz", n(0.02)),
            ("E", n(2e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("alpha", n(alpha)),
            ("beta", n(beta)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    // slow ramp (quasi-static), hold, sudden release at 0.3 s: free decay from the static shape
    let ld = bld.add(
        "force",
        "Load",
        500.0,
        100.0,
        &[
            ("dir", v3(0.0, 0.0, -10.0)),
            ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.25, 1.0], [0.3, 1.0], [0.3001, 0.0], [5.0, 0.0]] })),
        ],
    );
    bld.con(ld, "to", bm, "end B");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.85;
    p.study.dt = dt;
    p.study.out_dt = 2.5e-4;
    p.study.integrator = integrator;
    p.study.solver_qr = false;
    run(&p, 0)
}

#[test]
fn rayleigh_damping_decay() {
    let (l, w, e, rho) = (1.0f64, 0.02f64, 2e11f64, 7800.0f64);
    let omega = 1.875104f64.powi(2) / (l * l) * (e * w * w / 12.0 / rho).sqrt();
    let dt = 2e-5;
    let mut fails = vec![];
    for (what, alpha, beta) in [("β", 0.0, 1e-3), ("α", 10.0, 0.0)] {
        let zeta = beta * omega / 2.0 + alpha / (2.0 * omega);
        for integ in [Integrator::EulerImplicitLinearized, Integrator::Hht] {
            let r = run_decay(alpha, beta, integ, dt);
            let z = channel(&r, "Beam", "end B displacement z");
            let got = decay_ratio(&r.time, &z, 0.33, omega);
            // implicit Euler adds the numerical damping ω·h/2
            let exact = zeta + if integ == Integrator::EulerImplicitLinearized { omega * dt / 2.0 } else { 0.0 };
            if rel(got, exact) >= 0.03 {
                fails.push(format!("{what} damping, {}: ζ = {got:.5} vs {exact:.5}", integ.name()));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
