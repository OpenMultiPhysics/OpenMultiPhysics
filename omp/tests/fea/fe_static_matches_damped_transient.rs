//! Static versus long-time transient agreement: a damped FE cantilever under a constant tip load, started at rest, settles
//! on the static deflection δ = P·L³/(3·E·I) (the transient solution of a damped structure tends to the static one).
//!
//! Beam L = 1 m, 0.02 × 0.02 m section, E = 2e11 Pa (EI = 2666.7 N·m²), ρ = 7800 kg/m³, no gravity, tip load P = 100 N along -z
//! applied at t = 0 (δ = 0.0125 m, 1.25 % of L: small enough for the linear formula). Stiffness-proportional Rayleigh
//! damping β = 5.8e-3 s gives the first bending mode (ω1 = 1.875²·sqrt(EI/(ρ·A·L⁴)) = 102.8 rad/s) a damping ratio
//! ζ = β·ω1/2 = 0.30, so the response decays as exp(-ζ·ω1·t) = exp(-30.6·t) and has settled to e^-18 = 1.5e-8 of its
//! amplitude at t = 0.6 s (higher modes are damped more strongly). Elements: Euler beam and IGA (Cosserat rod); integrators:
//! the default (implicit Euler, linearized) and HHT-α, dt = 0.5 ms.
//! Tolerance: 0.5 % on the final tip deflection (the runs gave -1.2498e-2 m for the Euler beam, 0.015 % from δ, and
//! -1.2493e-2 m for the IGA beam, 0.055 %: the IGA element error for a tip load, no remaining oscillation). The step
//! response also overshoots the static value (peak 1.33·δ for the Euler beam, 1.13·δ for the IGA beam in the runs), which
//! must be seen so that the test cannot pass with a solution that never moved: the peak deflection must exceed 1.05·δ.

use crate::common::*;

#[test]
fn fe_static_matches_damped_transient() {
    let (l, w, e, p_load) = (1.0f64, 0.02f64, 2e11f64, 100.0f64);
    let delta = p_load * l.powi(3) / (3.0 * e * w.powi(4) / 12.0);
    let mut fails = vec![];
    for el in ["Euler beam", "IGA beam (Cosserat rod)"] {
        for integrator in [Integrator::EulerImplicitLinearized, Integrator::Hht] {
            let mut bld = B::new("damped cantilever", "");
            let bm = bld.add(
                "fe_line",
                "Beam",
                300.0,
                100.0,
                &[
                    ("element", ch(el)),
                    ("size", n(0.1)),
                    ("min_size", n(0.1)),
                    ("wy", n(w)),
                    ("wz", n(w)),
                    ("E", n(e)),
                    ("nu", n(0.0)),
                    ("rho", n(7800.0)),
                    ("beta", n(5.8e-3)),
                    ("gravity", b(false)),
                ],
            );
            bld.set_fe(bm, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
            bld.fix(bm, "end A", 100.0, 100.0);
            let ld = bld.add(
                "force",
                "TipLoad",
                500.0,
                100.0,
                &[("dir", v3(0.0, 0.0, -p_load)), ("fn", f(FnSpec::Const { v: 1.0 }))],
            );
            bld.con(ld, "to", bm, "end B");
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.gravity = [0.0; 3];
            p.study.t_end = 0.6;
            p.study.dt = 5e-4;
            p.study.out_dt = 0.01;
            p.study.integrator = integrator;
            p.study.solver_qr = false;
            let r = run(&p, 0);
            let z = channel(&r, "Beam", "end B displacement z");
            let (fin, peak) = (-z[z.len() - 1], -z.iter().cloned().fold(0.0, f64::min));
            if rel(fin, delta) >= 0.005 {
                fails.push(format!(
                    "{el}, {}: final tip deflection {fin:.5e} m vs static {delta:.5e} m",
                    integrator.name()
                ));
            }
            if peak < 1.05 * delta {
                fails.push(format!(
                    "{el}, {}: peak deflection {peak:.5e} m does not overshoot the static value {delta:.5e} m",
                    integrator.name()
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
