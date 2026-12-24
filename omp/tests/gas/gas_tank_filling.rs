//! Filling a rigid adiabatic tank from a 10 bar, 300 K air supply through a choked orifice. The first law of the
//! open system with the supply enthalpy h_in: m(t)·e(T(t)) = m0·e(T0) + (m(t) − m0)·h_in at every instant (no
//! work, no heat); for an initially near-empty tank the gas ends near γ·T_in (≈ 420 K).

use crate::common::*;

#[test]
fn tank_filling_follows_the_first_law() {
    let (v, p0, t0, p_in, t_in) = (0.01, 1.0e4, 300.0, 1.0e6, 300.0);
    let mut b = B::new("tank filling", "");
    let sup = b.add(
        "gas_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p_in })), ("T", f(FnSpec::Const { v: t_in }))],
    );
    let ori = b.add("gas_orifice", "Orifice", 200.0, 0.0, &[("d", n(0.002)), ("cd", n(0.8))]);
    let tank = b.add("gas_volume", "Tank", 400.0, 0.0, &[("v", n(v)), ("p0", n(p0)), ("T0", n(t0))]);
    b.con(sup, "node", ori, "a");
    b.con(ori, "b", tank, "a");
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 40.0;
    s.dt = 2e-3;
    s.out_dt = 0.1;
    let r = run(&b.p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let m0 = p0 * v / (mix.r * t0);
    let (m, t, p) = (channel(&r, "Tank", "mass"), channel(&r, "Tank", "temperature"), channel(&r, "Tank", "pressure"));
    for k in (0..r.time.len()).step_by(10) {
        let e = (m0 * mix.e(t0) + (m[k] - m0) * mix.h(t_in)) / m[k];
        let te = mix.t_from_e(e, t[k]);
        assert_rel_below(t[k], te, 0.003, &format!("t = {}: T vs first law", r.time[k]));
        assert_rel_below(
            p[k],
            m[k] * mix.r * t[k] / v,
            1e-6,
            &format!("t = {}: p vs ideal gas m R T / V [Pa]", r.time[k]),
        );
    }
    // filled: the pressure reaches the supply, the gas is hot (γ·T_in for an empty tank, a little less here)
    let pf = *p.last().unwrap();
    assert_rel_below(pf, p_in, 0.01, "final pressure");
    let tf = *t.last().unwrap();
    assert!(tf > 400.0 && tf < 1.4 * t_in, "final temperature {tf} K");
}
