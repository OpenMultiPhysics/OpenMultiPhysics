//! Neo-Hookean multiphysics solid in uniaxial tension against the closed-form stress-stretch curve of the incompressible
//! material: the Cauchy stress is σ = μ (λ² − 1/λ), i.e. the nominal stress (force over the reference area) is
//! P = σ / λ = μ (λ − 1/λ²) (Treloar, The Physics of Rubber Elasticity; Holzapfel, Nonlinear Solid Mechanics, section 6.4).
//!
//! A rubber strip (L = 0.1 m, 0.01 × 0.01 m, Hexa 8 of 2.5 mm, μ = 0.5 MPa, ν = 0.499 so K / μ = 500, E = 2 μ (1 + ν))
//! is clamped at x = 0 and pulled by the nominal stress P on its end face in a nonlinear static study (dead load on the
//! reference area). The stretch is read in the free gauge half x ∈ [L/2, L] (5 widths from the clamp, where the lateral
//! restraint of the root no longer acts): λ = 1 + (u_tip − u_mid) / (L/2). For P = 0.15, 0.5 and 1.0 MPa the closed form
//! gives λ = 1.11066, 1.46557 and 2.20557 (stretch 2.2, true stress 2.2 MPa). The runs gave the stretch within 0.006,
//! 0.012 and 0.009 % of it; the tip displacement alone is 1.1 to 1.5 % short, because the clamp holds back the lateral
//! contraction near the root, which is why the gauge is used. Tolerance 0.1 %: the residual compressibility of ν = 0.499
//! changes the stretch by about P / K ~ 6e-4 at most.

use crate::common::*;

/// Stretch of the incompressible neo-Hookean solid under the nominal stress `p`, from P = μ (λ − 1/λ²) by bisection.
fn stretch(p: f64, mu: f64) -> f64 {
    let g = |l: f64| mu * (l - l.powi(-2)) - p;
    let (mut a, mut b) = (1.0, 6.0);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if g(m) < 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    0.5 * (a + b)
}

#[test]
fn neo_hookean_uniaxial_closed_form() {
    let (l, mu, nu) = (0.1f64, 0.5e6f64, 0.499f64);
    let e = 2.0 * mu * (1.0 + nu);
    for p in [0.15e6, 0.5e6, 1.0e6] {
        let (kind, key, option) = ("fe_solid", "physics", "Hyperelastic Neo-Hookean (multiphysics)");
        let mut bld = B::new("strip", "");
        let bar = bld.add(
            kind,
            "Strip",
            300.0,
            100.0,
            &[
                (key, ch(option)),
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(0.0025)),
                ("min_size", n(0.0025)),
                ("E", n(e)),
                ("nu", n(nu)),
                ("rho", n(1100.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            bar,
            solid_box(
                [0.0; 3],
                [l, 0.01, 0.01],
                vec![
                    plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                    plane_area("mid", [0.5 * l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                ],
            ),
        );
        bld.fix(bar, "root", 100.0, 100.0);
        let pl = bld.add("pressure", "Pull", 500.0, 100.0, &[("p", n(p)), ("flip", b(true))]);
        bld.con(pl, "surface", bar, "tip");
        let mut pr = bld.p;
        static_study(&mut pr);
        let r = run(&pr, 0);
        let u_tip = last(&r, "Strip", "tip mean displacement x");
        let u_mid = last(&r, "Strip", "mid mean displacement x");
        let lam = 1.0 + (u_tip - u_mid) / (0.5 * l);
        let exact = stretch(p, mu);
        println!(
            "P = {p:.3e} Pa: gauge stretch {lam:.5} vs closed form {exact:.5} ({:+.4} %), Cauchy stress mu (l^2 - 1/l) = {:.4e} Pa",
            100.0 * (lam / exact - 1.0),
            mu * (lam * lam - 1.0 / lam)
        );
        assert!(rel(lam, exact) < 1e-3, "P = {p}: stretch {lam} vs {exact}");
        // the Cauchy stress of the measured stretch is the nominal stress times the stretch (area contraction)
        assert!(
            rel(mu * (lam * lam - 1.0 / lam), p * lam) < 3e-3,
            "P = {p}: Cauchy stress {} Pa vs P·λ = {} Pa",
            mu * (lam * lam - 1.0 / lam),
            p * lam
        );
    }
}
