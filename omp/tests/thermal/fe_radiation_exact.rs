//! Radiation from the end face of a conducting bar (multiphysics thermal part): net exchange with a large enclosure,
//! q = ε·σ·(T_env⁴ − T⁴) into the surface (Stefan-Boltzmann, absolute temperatures).
//!
//! A bar (L = 0.2 m, 0.02 × 0.02 m, k = 50 W/(m·K)) is held at T0 at x = 0 and radiates (ε = 1) from its end face
//! x = L; the other faces are insulated. Steady state (linear elements are exact for the linear profile):
//! k·(T0 − T_L)/L = ε·σ·(T_L⁴ − T_env⁴), solved for T_L by Newton's method in the test.
//! * hot bar in a cold enclosure, T0 = 1300 K, T_env = 300 K: T_L = 1038.26 K;
//! * cold bar in a hot enclosure, T0 = 300 K, T_env = 1000 K: T_L = 511.31 K, the end heats up and the radiation
//!   feeds k·A·(T_L − T0)/L = 21.1 W into the part.
//!
//! The run is transient to steady state (diffusion time L²·ρ·c/k = 80 s, run 1500 s with Euler implicit at dt = 20 s).
//! Tolerance 0.05 K on the end temperature (the remaining transient is below 1e-6 K, the discretization is exact) and
//! 0.5 % on the heat flow. A fourth power of the temperature difference instead of the difference of the fourth
//! powers gives 1170 K and 213 K (the cold bar would cool below both temperatures).
//! Source: Incropera et al., Fundamentals of Heat and Mass Transfer, eq. 1.7 (net radiation exchange of a small
//! surface in a large enclosure).

use crate::common::*;

const SIGMA: f64 = 5.670374419e-8;

#[test]
fn fe_radiation_exact() {
    let (l, side, k) = (0.2f64, 0.02f64, 50.0f64);
    let mut fails = vec![];
    for (t0, tenv) in [(1300.0f64, 300.0f64), (300.0, 1000.0)] {
        // steady end temperature: k·(T0 − T)/L − σ·(T⁴ − T_env⁴) = 0
        let mut exact = 0.5 * (t0 + tenv);
        for _ in 0..50 {
            let res = k * (t0 - exact) / l - SIGMA * (exact.powi(4) - tenv.powi(4));
            exact += res / (k / l + 4.0 * SIGMA * exact.powi(3));
        }
        let mut bld = B::new("radiating bar", "");
        let bar = bld.add(
            "fe_solid",
            "Bar",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermal (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(0.01)),
                ("min_size", n(0.01)),
                ("k", n(k)),
                ("rho", n(1000.0)),
                ("cp", n(100.0)),
                ("T0", n(t0)),
            ],
        );
        bld.set_fe(
            bar,
            solid_box(
                [0.0; 3],
                [l, side, side],
                vec![plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
            ),
        );
        let tb = bld.add("temperature_bc", "Root", 100.0, 100.0, &[("T", f(FnSpec::Const { v: t0 }))]);
        bld.con(tb, "surface", bar, "x0");
        let rad = bld.add(
            "radiation_bc",
            "Radiation",
            500.0,
            100.0,
            &[("Tenv", f(FnSpec::Const { v: tenv })), ("emissivity", n(1.0))],
        );
        bld.con(rad, "surface", bar, "x1");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 1500.0;
        p.study.dt = 20.0;
        p.study.out_dt = 100.0;
        p.study.integrator = Integrator::EulerImplicit;
        p.study.gravity = [0.0; 3];
        let r = run(&p, 0);
        let tl = last(&r, "Bar", "x1 temperature mean");
        let q = last(&r, "Radiation", "heat flow into part");
        let q_exact = k * side * side * (exact - t0) / l;
        println!(
            "T0 = {t0} K, T_env = {tenv} K: end temperature {tl:.4} K (exact {exact:.4} K), radiation heat flow {q:.4} W (exact {q_exact:.4} W)"
        );
        if (tl - exact).abs() > 0.05 {
            fails.push(format!("T0 = {t0} K, T_env = {tenv} K: end temperature {tl} K vs {exact} K"));
        }
        if rel(q, q_exact) > 5e-3 {
            fails.push(format!("T0 = {t0} K, T_env = {tenv} K: radiation heat flow {q} W vs {q_exact} W"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
