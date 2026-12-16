//! Arc-length continuation of a Static study (ChStaticArcLengthAnalysis) through the snap-through of a shallow
//! two-bar (von Mises) truss: supports at x = ±a, apex at height h, vertical load λ·P at the apex. With the apex
//! deflection w and the bar length L = √(a² + (h − w)²), equilibrium is P(w) = 2·EA·(h − w)·(1/L − 1/L₀), with a
//! limit point at L³ = a²·L₀, a branch of negative load up to w = 2h (inverted truss) and rising load beyond. Every
//! converged point of the path must lie on P(w) (Newton tolerance), the path must pass the limit point and the negative
//! branch, and it must end exactly at the final load factor beyond w = 2h.

use crate::common::*;

#[test]
fn arclength_snap_through_truss() {
    let (a, h, d, e, p) = (1.0f64, 0.1f64, 0.01f64, 2.1e11f64, 5000.0f64);
    let ea = e * std::f64::consts::PI * d * d / 4.0;
    let l0 = (a * a + h * h).sqrt();
    let load = |w: f64| {
        let l = (a * a + (h - w) * (h - w)).sqrt();
        2.0 * ea * (h - w) * (1.0 / l - 1.0 / l0)
    };
    let l_lim = (a * a * l0).cbrt();
    let p_lim = load(h - (l_lim * l_lim - a * a).sqrt()); // 6285 N

    let mut bld = B::new("von Mises truss", "");
    let tr = bld.add(
        "fe_line",
        "Truss",
        300.0,
        100.0,
        &[
            ("element", ch("Truss bar")),
            ("size", n(1.5)),
            ("min_size", n(1.5)),
            ("d", n(d)),
            ("E", n(e)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(tr, line(vec![[-a, 0.0, 0.0], [0.0, 0.0, h], [a, 0.0, 0.0]], vec![near_area("apex", [0.0, 0.0, h])]));
    bld.fix(tr, "end A", 100.0, 100.0);
    bld.fix(tr, "end B", 100.0, 200.0);
    let guide = bld.add(
        "fixed_support",
        "Guide",
        100.0,
        300.0,
        &[("cx", b(false)), ("cz", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(guide, "to", tr, "apex");
    let ld = bld.add("force", "Load", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", tr, "apex");
    let mut pr = bld.p;
    pr.study.kind = StudyKind::Static;
    pr.study.gravity = [0.0; 3];
    pr.study.static_nonlinear = true;
    pr.study.static_continuation = omp::model::StaticContinuation::ArcLength;
    pr.study.arc_lambda_end = 2.0;
    pr.study.arc_dlambda = 0.05;
    pr.study.arc_steps = 300;
    let r = run(&pr, 0);

    let lambda = channel(&r, "study", "load factor");
    let has = |name: &str| r.channels.iter().any(|c| c.comp == "Truss" && c.name == name);
    let uz = if has("apex displacement z") {
        channel(&r, "Truss", "apex displacement z")
    } else {
        channel(&r, "Truss", "apex mean displacement z")
    };
    assert_eq!(lambda.len(), uz.len());
    assert!(lambda.len() >= 10, "only {} points on the path", lambda.len());

    let mut fails = vec![];
    let (mut lmax, mut lmin) = (f64::MIN, f64::MAX);
    for k in 0..lambda.len() {
        let w = -uz[k];
        if (lambda[k] * p - load(w)).abs() > 1e-4 * p_lim {
            fails.push(format!("point {k}: λ·P = {:.3} N, P(w = {w:.5} m) = {:.3} N", lambda[k] * p, load(w)));
        }
        if k > 0 && w <= -uz[k - 1] {
            fails.push(format!("point {k}: the deflection does not grow along the path ({w:.5} m)"));
        }
        if w < 2.0 * h {
            lmax = lmax.max(lambda[k]);
            lmin = lmin.min(lambda[k]);
        }
    }
    let lim = p_lim / p; // 1.2571
    if !(lmax <= lim * (1.0 + 1e-6) && lmax > 0.95 * lim) {
        fails.push(format!("largest load factor before the inversion {lmax:.5}, limit {lim:.5}"));
    }
    if lmin > -0.95 * lim {
        fails.push(format!("the path did not follow the negative branch (smallest load factor {lmin:.5})"));
    }
    if rel(*lambda.last().unwrap(), 2.0) > 1e-9 || -uz.last().unwrap() <= 2.0 * h {
        fails.push(format!("end of path: λ = {}, w = {}", lambda.last().unwrap(), -uz.last().unwrap()));
    }
    if rel(metric(&r, "study", "limit load factor"), lim) >= 0.05 {
        fails.push(format!("limit load factor metric {} vs {lim:.5}", metric(&r, "study", "limit load factor")));
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
