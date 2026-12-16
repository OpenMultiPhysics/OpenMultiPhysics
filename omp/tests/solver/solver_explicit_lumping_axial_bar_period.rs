//! Explicit time integration with diagonal mass lumping (study `explicit_lumping`) on a free-free axial bar: the period of
//! the first axial mode.
//!
//! Bar of L = 1 m (square 0.02 m, E = 200 GPa, rho = 7800 kg/m3, nu = 0, Rayleigh beta = 0) of Euler beam elements, a step load of +/-1 kN on
//! its two ends (a self-equilibrated pair, so no rigid-body motion and no support constraint, whose penalty stiffness would
//! enter the lumped system). The elongation u_B - u_A of a free-free bar oscillates about the static value F L/(E A) =
//! 1.25e-5 m with the period of its first axial mode, T = 2L/c with c = sqrt(E/rho) = 5063.7 m/s: T = 394.97 us
//! (Graff, Wave Motion in Elastic Solids, sec. 1.2).
//! Lumped (diagonal) mass and linear elements give the discrete frequencies omega_h = (2c/h) sin(k h/2) (k = pi/L, h = L/N;
//! Hughes, The Finite Element Method, sec. 7.3), i.e. a period longer than the exact one:
//!   T_h = T (kh/2) / sin(kh/2) = T (1 + (kh)^2/24 + ...),  N = 10: +0.412 %,  N = 20: +0.103 %.
//! (A consistent mass would give the opposite sign, T (1 - (kh)^2/24).)
//! The period is read from a Hann-windowed Fourier peak of the elongation over 20 periods with parabolic refinement (a
//! mean-crossing count is biased by the higher modes of the step response, 1/n^2 of the odd modes, by a few 1e-3). The
//! leapfrog and the semi-implicit Euler steps (dt = 2 us and 1 us, a tenth of the stability limit h/c = 20 us / 10 us) add
//! (omega dt)^2/24 = 4e-5, so the period matches T_h within 5e-4 (the estimator itself reproduces T_h to 1e-4: the runs gave
//! +0.408 % and +0.102 %). Rayleigh beta must be 0: the default beta = 1e-4 s lowers the explicit stable step of the highest
//! mode to dt0 / (sqrt(1 + zeta^2) + zeta), zeta = beta / dt0 (1.93 us for h = 0.1 m), and the run at dt = 2 us diverges.
//! Also checked: the sign, and that doubling N cuts the error by 4 (second-order convergence).

use crate::common::*;

const L: f64 = 1.0;
const E: f64 = 2e11;
const RHO: f64 = 7800.0;

fn bar_run(n_el: usize, integrator: Integrator, dt: f64) -> CaseResult {
    let h = L / n_el as f64;
    let mut bld = B::new("bar", "");
    let bar = bld.add(
        "fe_line",
        "Bar",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(0.02)),
            ("wz", n(0.02)),
            ("E", n(E)),
            ("nu", n(0.0)),
            ("rho", n(RHO)),
            ("beta", n(0.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_geom_mesh(bar, line_asset(vec![[0.0; 3], [L, 0.0, 0.0]], vec![], h), ElemShape::Seg2, h, h, 1.3);
    for (name, end, sign) in [("LoadA", "end A", -1.0), ("LoadB", "end B", 1.0)] {
        let fx = bld.add(
            "force",
            name,
            500.0,
            100.0,
            &[("dir", v3(sign * 1e3, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))],
        );
        bld.con(fx, "to", bar, end);
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.integrator = integrator;
    p.study.explicit_lumping = true;
    p.study.dt = dt;
    p.study.t_end = 8e-3;
    p.study.out_dt = 1e-5;
    run(&p, 0)
}

/// Period of the dominant oscillation of `y(t)` near `1/t_guess`: peak of the Hann-windowed power spectrum (mean removed),
/// refined by a parabola through the peak and its two neighbours.
fn peak_period(t: &[f64], y: &[f64], t_guess: f64) -> f64 {
    let n = y.len();
    let mean = y.iter().sum::<f64>() / n as f64;
    let win: Vec<f64> =
        (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()).collect();
    let power = |f: f64| {
        let (mut c, mut s) = (0.0, 0.0);
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * f * t[i];
            c += win[i] * (y[i] - mean) * a.cos();
            s += win[i] * (y[i] - mean) * a.sin();
        }
        c * c + s * s
    };
    let (f0, span, npts) = (1.0 / t_guess, 0.06, 1201usize);
    let df = f0 * 2.0 * span / (npts - 1) as f64;
    let (mut best, mut fbest) = (-1.0, f0);
    for k in 0..npts {
        let f = f0 * (1.0 - span) + df * k as f64;
        let p = power(f);
        if p > best {
            best = p;
            fbest = f;
        }
    }
    let (pm, pp) = (power(fbest - df), power(fbest + df));
    let d = 0.5 * (pm - pp) / (pm - 2.0 * best + pp);
    1.0 / (fbest + d * df)
}

fn first_period(r: &CaseResult) -> (f64, f64) {
    let a = channel(r, "Bar", "end A displacement x");
    let bb = channel(r, "Bar", "end B displacement x");
    let y: Vec<f64> = a.iter().zip(&bb).map(|(p, q)| q - p).collect();
    let t_exact = 2.0 * L / (E / RHO).sqrt();
    let static_stretch = 1e3 * L / (E * 0.02 * 0.02);
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    assert!(rel(mean, static_stretch) < 0.02, "mean elongation {mean} m vs F L/(E A) = {static_stretch} m");
    (peak_period(&r.time, &y, t_exact), t_exact)
}

#[test]
fn explicit_lumping_axial_bar_period() {
    let mut errs = vec![];
    for (n_el, dt) in [(10usize, 2e-6), (20, 1e-6)] {
        let (t, t_exact) = first_period(&bar_run(n_el, Integrator::Leapfrog, dt));
        let x = std::f64::consts::PI / (2.0 * n_el as f64); // k h / 2
        let t_h = t_exact * x / x.sin();
        assert!(t > t_exact, "N = {n_el}: lumped period {t} s must exceed the exact 2L/c = {t_exact} s");
        assert!(
            rel(t, t_h) < 5e-4,
            "N = {n_el}: period {t} s vs lumped-mass dispersion {t_h} s (exact 2L/c = {t_exact} s)"
        );
        errs.push(t / t_exact - 1.0);
    }
    assert!(
        (errs[0] / errs[1] - 4.0).abs() < 0.3,
        "error ratio N = 10 / N = 20: {} (expected 4 for a second-order scheme)",
        errs[0] / errs[1]
    );
    let (t, t_exact) = first_period(&bar_run(10, Integrator::EulerSemiImplicit, 2e-6));
    let x = std::f64::consts::PI / 20.0;
    assert!(rel(t, t_exact * x / x.sin()) < 5e-4, "semi-implicit Euler: period {t} s vs {} s", t_exact * x / x.sin());
}
