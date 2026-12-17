//! Strong vs. staggered fluid–structure coupling on a heavy body (mass ratio m_s/(ρπR²) = 10), where both are stable:
//! a spring-mounted cylinder (D = 10 mm, f_n = 2.5 Hz) in still air in the 2D lattice (640 cells), detailed coupling,
//! free decay. The sub-iterations save and restore the lattice and the Chrono system every step; the run must give
//! the same frequency as the staggered run (within 1 %). The decay differs by a known amount: the staggered load
//! answers the velocity of the previous step, a lag Δt of the added-mass force −m_a·a(t − Δt) ≈ −m_a·a − m_a·Δt·ω²·v,
//! i.e. an extra damping rate σ = m_a·Δt·ω²/(2·(m_s + m_a)) (0.068 1/s at 640 cells, with m_a from the measured
//! frequency; measured 0.673 against 0.606 1/s, a difference of 0.067 1/s, within 1.2 % of σ; tolerance 10 %).
//! The strong run has no such lag. Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn strong_coupling_matches_staggered_on_heavy_cylinder() {
    if !crate::common::require_lbm() {
        return;
    }
    let mut p = demo_id("cfd_viv_2d");
    let id = |p: &Project, name: &str| p.components.iter().find(|c| c.name == name).unwrap().id;
    let (cyl, dom, fsi) = (id(&p, "Cylinder"), id(&p, "Channel"), id(&p, "Cylinder flow"));
    p.set(cyl, "vel", v3(0.0, 0.03, 0.0));
    p.set(fsi, "coupling", ch(omp::cfd::defs::COUPLINGS[1]));
    p.set(dom, "u_inf", f(FnSpec::Const { v: 0.0 }));
    p.set(dom, "u_ref", n(0.15));
    p.set(dom, "cells", i(640));
    p.set(dom, "frame_px", i(32));
    p.study.t_end = 2.0;
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    let r1 = run(&p, 0);
    p.set(dom, "fsi_iter", i(4));
    p.set(dom, "fsi_tol", n(1e-4));
    let r4 = run(&p, 0);
    let (y1, y4) = (channel(&r1, "Cylinder", "position y"), channel(&r4, "Cylinder", "position y"));
    let (f1, f4) = (1.0 / period(&r1.time, &y1, 0.2), 1.0 / period(&r4.time, &y4, 0.2));
    assert!(rel(f4, f1) < 0.01, "frequency strong {f4} Hz vs staggered {f1} Hz");
    // decay rates from the peaks of |y − mean| after the start (log-linear fit)
    let decay = |r: &CaseResult, y: &[f64]| {
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let pk: Vec<(f64, f64)> = (1..y.len() - 1)
            .filter(|&i| {
                r.time[i] > 0.2
                    && (y[i] - mean).abs() >= (y[i - 1] - mean).abs()
                    && (y[i] - mean).abs() >= (y[i + 1] - mean).abs()
            })
            .map(|i| (r.time[i], (y[i] - mean).abs().ln()))
            .collect();
        let n = pk.len() as f64;
        let (st, sl) = (pk.iter().map(|p| p.0).sum::<f64>() / n, pk.iter().map(|p| p.1).sum::<f64>() / n);
        let num: f64 = pk.iter().map(|p| (p.0 - st) * (p.1 - sl)).sum();
        let den: f64 = pk.iter().map(|p| (p.0 - st).powi(2)).sum();
        -num / den
    };
    let (s1, s4) = (decay(&r1, &y1), decay(&r4, &y4));
    // the staggered scheme's lag damping from the strong run's frequency (m_s + m_a = k/ω²)
    let m_s = 9.45e-4;
    let w = 2.0 * std::f64::consts::PI * f4;
    let m_tot = m_s * (2.0 * std::f64::consts::PI * 2.5f64).powi(2) / (w * w);
    let sigma = (m_tot - m_s) * p.study.dt * w * w / (2.0 * m_tot);
    assert!(s4 > 0.0 && s1 > s4, "decay rates: strong {s4} 1/s, staggered {s1} 1/s");
    // 10% tolerance covers finite peak-sampling resolution (out_dt = 0.02 s) and O(dt^2) lag terms (measured 1.2%).
    assert!(
        rel(s1 - s4, sigma) < 0.10,
        "staggered − strong decay rate {} 1/s, expected the one-step lag damping {sigma} 1/s",
        s1 - s4
    );
    // a heavy body converges in one or two sub-iterations
    let its = channel(&r4, "Channel", "coupling iterations");
    let mean_its = its.iter().skip(1).sum::<f64>() / (its.len() - 1) as f64;
    assert!(mean_its <= 3.0, "mean coupling iterations {mean_its}");
}
