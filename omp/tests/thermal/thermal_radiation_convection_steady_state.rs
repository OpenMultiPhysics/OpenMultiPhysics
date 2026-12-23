//! Steady state of a node heated by P = 40 W and cooled by a Convection and a Radiation to surroundings at 290 K
//! (h = 10 W/(m²·K), ε = 0.8, A = 0.05 m²): P = h·A·(T − T_f) + ε·σ·A·(T⁴ − T_env⁴), σ = 5.670374419e-8 W/(m²·K⁴).
//! Static study; the balance evaluated at the computed T must return P to 1e-6 relative, and the two heat flows add up
//! to P (1e-6).

use crate::common::*;

#[test]
fn thermal_radiation_convection_steady_state() {
    // P = h·A·(T − T_f) + ε·σ·A·(T⁴ − T_env⁴), both open ends at 290 K
    let (pw, h, eps, area, tinf) = (40.0, 10.0, 0.8, 0.05, 290.0);
    let mut b = B::new("rad", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", f(FnSpec::Const { v: pw }))]);
    let cv = b.add(
        "th_convection",
        "Conv",
        150.0,
        0.0,
        &[("h", n(h)), ("area", n(area)), ("Tf", f(FnSpec::Const { v: tinf }))],
    );
    let rd = b.add(
        "th_radiation",
        "Rad",
        150.0,
        100.0,
        &[("emissivity", n(eps)), ("area", n(area)), ("Tenv", f(FnSpec::Const { v: tinf }))],
    );
    b.con(cv, "surface", q, "node");
    b.con(rd, "surface", q, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    let r = run(&p, 0);
    let t = last(&r, "Q", "temperature");
    let sigma = 5.670374419e-8;
    let balance = h * area * (t - tinf) + eps * sigma * area * (t.powi(4) - tinf.powi(4));
    assert_rel_below(balance, pw, 1e-6, &format!("T = {t}: energy balance"));
    assert_rel_below(
        last(&r, "Conv", "heat flow") + last(&r, "Rad", "heat flow"),
        pw,
        1e-6,
        "Conv + Rad heat flow vs source power",
    );
}
