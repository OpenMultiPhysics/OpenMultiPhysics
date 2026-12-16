//! Thermal stress: a slender thermo-elastic bar (L/b = 20) heated uniformly by ΔT with both end
//! faces clamped cannot expand, so it carries the axial force |N| = E·α·ΔT·A (σ = −E·α·ΔT away
//! from the ends, where the lateral contraction is free).

use crate::common::*;

#[test]
fn thermal_stress_constrained_bar() {
    let (l, bw, e, alpha, dt) = (0.4f64, 0.02f64, 2e11f64, 1.2e-5f64, 50.0f64);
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
            ("E", n(e)),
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
    bld.fix(bar, "x1", 100.0, 200.0);
    let t = bld.add("temperature_bc", "Heat", 500.0, 100.0, &[("T", f(FnSpec::Const { v: 293.0 + dt }))]);
    bld.con(t, "surface", bar, "all");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let exact = e * alpha * dt * bw * bw;
    let fails: Vec<String> = r
        .channels
        .iter()
        .filter(|c| c.name == "reaction Fx")
        .map(|c| (c.comp.clone(), last(&r, &c.comp, "reaction Fx")))
        .filter(|(_, v)| rel(v.abs(), exact) >= 0.03)
        .map(|(c, v)| format!("{c}: |Fx| = {:.1} N vs E·α·ΔT·A = {exact:.1} N", v.abs()))
        .collect();
    assert!(r.channels.iter().filter(|c| c.name == "reaction Fx").count() == 2, "two supports");
    assert!(fails.is_empty(), "{fails:#?}");
}
