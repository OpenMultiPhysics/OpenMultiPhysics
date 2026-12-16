//! Shear deformation of a deep cantilever (L/h = 5, square section, ν = 0.3) under a tip load:
//! the Timoshenko elements add the shear deflection P·L/(κ·G·A) to the Euler-Bernoulli
//! P·L³/(3·E·I) (κ = 5/6 for the tapered Timoshenko sections, Cowper's 10(1+ν)/(12+11ν) for the
//! IGA Cosserat rod), while the Euler beam gives the bending part only (3 % less here).

use crate::common::*;

#[test]
fn timoshenko_deep_beam() {
    let (l, h, e, nu, p) = (1.0f64, 0.2f64, 2e11f64, 0.3f64, 1e5f64);
    let (a, i, g) = (h * h, h.powi(4) / 12.0, e / (2.0 * (1.0 + nu)));
    let bend = p * l.powi(3) / (3.0 * e * i);
    let cowper = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let mut fails = vec![];
    for (el, kappa) in [
        ("Euler beam", f64::INFINITY),
        ("Tapered Timoshenko beam", 5.0 / 6.0),
        ("Tapered Timoshenko beam (FPM)", 5.0 / 6.0),
        ("IGA beam (Cosserat rod)", cowper),
    ] {
        let mut bld = B::new("deep cantilever", "");
        let bm = bld.add(
            "fe_line",
            "Beam",
            300.0,
            100.0,
            &[
                ("element", ch(el)),
                ("size", n(0.05)),
                ("min_size", n(0.05)),
                ("wy", n(h)),
                ("wz", n(h)),
                ("E", n(e)),
                ("nu", n(nu)),
                ("rho", n(7800.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(bm, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
        bld.fix(bm, "end A", 100.0, 100.0);
        let fz = bld.add(
            "force",
            "TipLoad",
            500.0,
            100.0,
            &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))],
        );
        bld.con(fz, "to", bm, "end B");
        let mut prj = bld.p;
        static_study(&mut prj);
        prj.study.static_nonlinear = false;
        let r = run(&prj, 0);
        let got = -last(&r, "Beam", "end B displacement z");
        let exact = bend + p * l / (kappa * g * a);
        if rel(got, exact) >= 0.005 {
            fails.push(format!("{el}: {got:.6e} vs {exact:.6e} (bending only {bend:.6e})"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
