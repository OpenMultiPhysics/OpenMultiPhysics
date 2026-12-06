//! Electro-thermal self-heating and temperature feedback on `el_nmos`, `el_npn`, and `el_diode`:
//!   1. `el_nmos` coupled via `heat` to `th_mass` + `th_convection` (R_th = 1 / (h * A) = 500 K/W):
//!      In both `StudyKind::Static` (fixed-point coupled equilibrium) and `Transient` steady state,
//!      junction temperature obeys exact power balance:
//!        T_j - T_amb = P_el * R_th,
//!      and self-heating alters V_th(T) = V_th0 + α_Vth * ΔT and μ(T) = μ_0 * (T/T_ref)^(-k_μ),
//!      producing a measurable I_DS drift relative to an isothermal baseline (T_j = T_amb) and
//!      matching `EkvmosParams::eval` at the converged T_j (< 1e-4).
//!   2. `el_npn` and Shockley `el_diode` coupled to `th_mass` + `th_convection` satisfy
//!      T_j - T_amb = P_el * R_th in steady-state Static equilibrium (< 1e-4 relative).

use crate::common::*;
use omp::circuit::semi::EkvmosParams;

#[test]
fn electrothermal_self_heating_nmos_npn_diode() {
    let t_amb_c = 25.0;
    let t_amb_k = t_amb_c + 273.15;
    let (h_conv, area) = (10.0, 2.0e-4); // R_th = 500 K/W
    let r_th = 1.0 / (h_conv * area);

    // 1. NMOS coupled vs isothermal baseline
    let build_nmos = |r_th_val: f64, coupled: bool| -> Project {
        let mut b = B::new("nmos_eth", "");
        let vdd = b.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
        let vgs = b.add("el_vsource", "Vgs", 0.0, 120.0, &[("dc", n(1.8))]);
        let m1 = b.add(
            "el_nmos",
            "M1",
            180.0,
            60.0,
            &[
                ("preset", ch("Generic 180 nm NMOS")),
                ("w", n(200.0e-6)), // large W so P_diss ~ 0.1 W -> ΔT ~ 50 K at R_th = 500 K/W
                ("l", n(180.0e-9)),
            ],
        );
        let gnd = b.add("el_ground", "GND", 180.0, 220.0, &[]);
        b.con(vdd, "p", m1, "d");
        b.con(vgs, "p", m1, "g");
        b.con(m1, "s", gnd, "p");
        b.con(m1, "b", gnd, "p");
        b.con(vdd, "n", gnd, "p");
        b.con(vgs, "n", gnd, "p");
        if coupled {
            let tm = b.add("th_mass", "Die", 320.0, 60.0, &[("c", n(1.0e-3)), ("T0", n(t_amb_k))]);
            let conv = b.add(
                "th_convection",
                "Conv",
                460.0,
                60.0,
                &[
                    ("h", n(1.0 / (r_th_val * area))),
                    ("area", n(area)),
                    ("Tf", f(FnSpec::Const { v: t_amb_k })),
                ],
            );
            b.con(m1, "heat", tm, "node");
            b.con(conv, "surface", tm, "node");
        }
        let mut p = b.p;
        p.study.circuit.t_amb = t_amb_c;
        p
    };

    let mut p_iso = build_nmos(r_th, false);
    p_iso.study.kind = StudyKind::Static;
    let r_iso = run(&p_iso, 0);
    let id_iso = last(&r_iso, "M1", "Ids");

    let mut p_hot = build_nmos(r_th, true);
    p_hot.study.kind = StudyKind::Static;
    let r_hot = run(&p_hot, 0);
    let id_hot = last(&r_hot, "M1", "Ids");
    let p_hot_w = last(&r_hot, "M1", "power");
    let tj_hot_c = last(&r_hot, "M1", "Tj");
    let t_die_k = last(&r_hot, "Die", "temperature");

    let dt_k = t_die_k - t_amb_k;
    assert!(dt_k > 10.0, "Expected substantial NMOS self-heating ΔT > 10 K, got {dt_k:.2} K");
    assert!(
        rel(dt_k, p_hot_w * r_th) < 1e-4,
        "NMOS steady energy balance ΔT={dt_k:.4} K vs P·R_th={:.4} K",
        p_hot_w * r_th
    );
    assert!((tj_hot_c - (t_die_k - 273.15)).abs() < 1e-3);
    assert!(
        (id_hot - id_iso).abs() / id_iso > 0.02,
        "Expected measurable electro-thermal Ids drift: hot={id_hot:.4e} A vs iso={id_iso:.4e} A"
    );

    // Cross-check Ids(Tj) against direct EKV evaluation at converged Tj
    let mut ep = EkvmosParams::nmos_180nm();
    ep.w = 200.0e-6;
    ep.l = 180.0e-9;
    ep.ad = 3.0 * ep.w * ep.l;
    ep.as_ = 3.0 * ep.w * ep.l;
    let ev_hot = ep.eval([1.8, 1.8, 0.0, 0.0], tj_hot_c);
    assert!(rel(id_hot, ev_hot.ids) < 1e-4, "Ids={id_hot:.6e} vs EKV(Tj)={:.6e}", ev_hot.ids);

    // Transient reaches the same coupled steady state (tau = R_th * C_th = 0.5 s)
    let mut p_tr = build_nmos(r_th, true);
    p_tr.study.kind = StudyKind::Transient;
    p_tr.study.t_end = 5.0; // 10 tau
    p_tr.study.dt = 0.02;
    p_tr.study.out_dt = 0.5;
    let r_tr = run(&p_tr, 0);
    assert!((last(&r_tr, "Die", "temperature") - t_die_k).abs() < 0.05);

    // 2. NPN BJT self-heating into th_mass + th_convection (R_th = 200 K/W)
    let r_th_bjt = 200.0;
    let mut bq = B::new("npn_eth", "");
    let vcc = bq.add("el_vsource", "Vcc", 0.0, 0.0, &[("dc", n(5.0))]);
    let ib = bq.add("el_isource", "Ib", 0.0, 120.0, &[("dc", n(2.0e-4))]);
    let q1 = bq.add("el_npn", "Q1", 180.0, 60.0, &[("preset", ch("Generic Small-Signal NPN"))]);
    let gq = bq.add("el_ground", "GND", 180.0, 220.0, &[]);
    let tmq = bq.add("th_mass", "PkgQ", 320.0, 60.0, &[("c", n(1e-3)), ("T0", n(t_amb_k))]);
    let convq = bq.add(
        "th_convection",
        "ConvQ",
        460.0,
        60.0,
        &[("h", n(1.0 / (r_th_bjt * area))), ("area", n(area)), ("Tf", f(FnSpec::Const { v: t_amb_k }))],
    );
    bq.con(vcc, "p", q1, "c");
    bq.con(ib, "p", q1, "b");
    bq.con(q1, "e", gq, "p");
    bq.con(vcc, "n", gq, "p");
    bq.con(ib, "n", gq, "p");
    bq.con(q1, "heat", tmq, "node");
    bq.con(convq, "surface", tmq, "node");
    let mut pq = bq.p;
    pq.study.kind = StudyKind::Static;
    pq.study.circuit.t_amb = t_amb_c;
    let rq = run(&pq, 0);
    let pq_w = last(&rq, "Q1", "power");
    let dt_q = last(&rq, "PkgQ", "temperature") - t_amb_k;
    assert!(dt_q > 5.0, "NPN self-heating ΔT={dt_q:.2} K");
    assert!(rel(dt_q, pq_w * r_th_bjt) < 1e-4, "NPN ΔT={dt_q:.4} K vs P·R_th={:.4} K", pq_w * r_th_bjt);

    // 3. Shockley el_diode self-heating into th_mass + th_convection (R_th = 100 K/W)
    let r_th_d = 100.0;
    let mut bd = B::new("diode_eth", "");
    let id_src = bd.add("el_isource", "Id", 0.0, 0.0, &[("dc", n(0.5))]);
    let d1 = bd.add(
        "el_diode",
        "D1",
        180.0,
        0.0,
        &[("mode", ch("Shockley (exponential)")), ("is", n(1e-12)), ("n", n(1.0)), ("rs", n(0.2))],
    );
    let gd = bd.add("el_ground", "GND", 180.0, 150.0, &[]);
    let tmd = bd.add("th_mass", "PkgD", 320.0, 0.0, &[("c", n(1e-3)), ("T0", n(t_amb_k))]);
    let convd = bd.add(
        "th_convection",
        "ConvD",
        460.0,
        0.0,
        &[("h", n(1.0 / (r_th_d * area))), ("area", n(area)), ("Tf", f(FnSpec::Const { v: t_amb_k }))],
    );
    bd.con(id_src, "p", d1, "p");
    bd.con(d1, "n", gd, "p");
    bd.con(id_src, "n", gd, "p");
    bd.con(d1, "heat", tmd, "node");
    bd.con(convd, "surface", tmd, "node");
    let mut pd = bd.p;
    pd.study.kind = StudyKind::Static;
    pd.study.circuit.t_amb = t_amb_c;
    let rd = run(&pd, 0);
    let pd_w = last(&rd, "D1", "power");
    let dt_d = last(&rd, "PkgD", "temperature") - t_amb_k;
    assert!(dt_d > 5.0, "Diode self-heating ΔT={dt_d:.2} K");
    assert!(rel(dt_d, pd_w * r_th_d) < 1e-4, "Diode ΔT={dt_d:.4} K vs P·R_th={:.4} K", pd_w * r_th_d);
}
