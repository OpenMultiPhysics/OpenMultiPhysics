//! Mirrors Chrono's btest_FEA_ANCFhexa_3843_LargeDisplacement (a brick-element cantilever) in the
//! linear regime: a slender solid bar clamped at one end with a tip load deflects as a
//! Timoshenko beam, δ = P·L³/(3EI) + P·L/(κ·G·A).

use crate::common::*;

#[test]
fn solid_cantilever_tip_load() {
    let (l, h, e, nu, p) = (1.0f64, 0.05f64, 2e9f64, 0.0f64, 1.0f64);
    let i_ = h.powi(4) / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let exact = p * l.powi(3) / (3.0 * e * i_) + p * l / (5.0 / 6.0 * g * h * h);
    for (el, size, tol) in [
        ("Hexa ANCF 3843", 0.025, 0.03),
        ("Hexa 20 (corotational)", 0.025, 0.005),
        ("Hexa 8 (corotational)", 0.0125, 0.06),
        ("Tetra 10 (corotational)", 0.025, 0.05),
    ] {
        let mut bld = B::new("bar", "");
        let bar = bld.add(
            "fe_solid",
            "Bar",
            300.0,
            100.0,
            &[
                ("element", ch(el)),
                ("size", n(size)),
                ("min_size", n(size)),
                ("E", n(e)),
                ("nu", n(nu)),
                ("rho", n(1000.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            bar,
            solid_box(
                [0.0, 0.0, 0.0],
                [l, h, h],
                vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
            ),
        );
        bld.fix(bar, "root", 100.0, 100.0);
        let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p))]);
        bld.con(fz, "to", bar, "tip");
        let mut pr = bld.p;
        static_study(&mut pr);
        let r = run(&pr, 0);
        let z = last(&r, "Bar", "tip mean displacement z");
        assert_rel_below(-z, exact, tol, &format!("{el}: tip deflection vs closed form"));
    }
}
