//! Free thermal expansion: a slender thermo-elastic bar (L/b = 20) clamped at one end and heated
//! uniformly by ΔT lengthens by α·ΔT·L (the clamp restrains the lateral expansion only next to
//! the clamped face). The thermo-elastic bar example warms up and grows in the same direction.

use crate::common::*;

#[test]
fn thermal_expansion_magnitude() {
    let (l, bw, alpha, dt) = (0.4f64, 0.02f64, 1.2e-5f64, 50.0f64);
    let mut bld = B::new("bar", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.01)),
            ("min_size", n(0.01)),
            ("E", n(2e11)),
            ("nu", n(0.3)),
            ("alpha", n(alpha)),
            ("T0", n(293.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l, bw, bw],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                all_area("all"),
            ],
        ),
    );
    bld.fix(bar, "x0", 100.0, 100.0);
    let t = bld.add("temperature_bc", "Heat", 500.0, 100.0, &[("T", f(FnSpec::Const { v: 293.0 + dt }))]);
    bld.con(t, "surface", bar, "all");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let ux = last(&r, "Bar", "x1 mean displacement x");
    let exact = alpha * dt * l;
    measure("bar_free_end_growth_m", ux, exact);
    assert_rel_below(ux, exact, 0.02, "free expansion vs α·ΔT·L");

    // the heated example bar grows (by about α·(T_mean − T0)·L)
    let r = run(&demo("Thermo-elastic bar"), 0);
    let tmean = last(&r, "Bar", "part temperature mean");
    let ux = last(&r, "Bar", "face x1 mean displacement x");
    let est = 1.2e-5 * (tmean - 293.0) * 0.2;
    measure("example_bar_growth_m", ux, est);
    assert!(ux > 0.0 && rel(ux, est) < 0.08, "{ux} vs {est}");
}
