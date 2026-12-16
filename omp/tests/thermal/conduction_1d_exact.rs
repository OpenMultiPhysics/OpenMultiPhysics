//! Steady one-dimensional heat conduction, which linear elements reproduce exactly:
//! * a slab held at T0 on one face and fed a heat flux q on the opposite one (scalar Tetra 4_P
//!   heat conduction, the "Heat conduction" example): T(L) = T0 + q·L/k;
//! * a bar held at T0 at x = 0 that convects (h, T∞) from its end face x = L (multiphysics thermal
//!   part, other faces insulated, transient run to steady state): T(L) = (k·T0/L + h·T∞)/(k/L + h).

use crate::common::*;

#[test]
fn conduction_1d_exact() {
    // flux-fed slab (example): L = 1 m, k = 200 W/(m·K), q = 2e4 W/m², T0 = 300 K → 400 K
    let r = run(&demo_id("thermal"), 0);
    let hot = last(&r, "Slab", "hot temperature mean");
    let exact = 300.0 + 2e4 * 1.0 / 200.0;
    assert!((hot - exact).abs() < 0.005 * (exact - 300.0), "flux slab: {hot} K vs {exact} K");

    // convecting bar
    let (l, k, h, t0, tinf) = (0.2f64, 50.0f64, 500.0f64, 400.0f64, 300.0f64);
    let mut bld = B::new("fin", "");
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
            [l, 0.02, 0.02],
            vec![plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    let tb = bld.add("temperature_bc", "Root", 100.0, 100.0, &[("T", f(FnSpec::Const { v: t0 }))]);
    bld.con(tb, "surface", bar, "x0");
    let cv = bld.add("convection_bc", "Cooling", 500.0, 100.0, &[("h", n(h)), ("Tinf", f(FnSpec::Const { v: tinf }))]);
    bld.con(cv, "surface", bar, "x1");
    let mut p = bld.p;
    // multiphysics thermal parts are solved in time: run to steady state (diffusion time
    // L²·ρc/k = 80 s; the static study refuses free temperatures of these parts)
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1500.0;
    p.study.dt = 10.0;
    p.study.out_dt = 100.0;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let tl = last(&r, "Bar", "x1 temperature mean");
    let exact = (k * t0 / l + h * tinf) / (k / l + h);
    assert!((tl - exact).abs() < 0.005 * (t0 - tinf), "convecting end: {tl} K vs {exact} K");
}
