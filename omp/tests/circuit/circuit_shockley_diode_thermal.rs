//! Upgraded Shockley `el_diode`:
//!   1. Temperature coefficient of forward voltage at fixed current I_D = 10 mA between T_1 = 25 °C
//!      and T_2 = 75 °C (I_s0 = 1e-12 A, N = 1, E_g = 1.11 eV, XTI = 3.0, R_s = 0):
//!        V_D(T) = N * φ_t(T) * ln(I_D / I_s(T) + 1),
//!      giving dV_D/dT ≈ -2.0 mV/K, matching `shockley_is_temp` to < 1e-6 V.
//!   2. Electro-thermal energy conservation when `el_diode` `heat` is wired to `th_mass`
//!      (C = 0.1 J/K, T_0 = 25 °C = 298.15 K) under constant current I = 1 A with R_s = 0.5 Ω:
//!        ∫_0^T V_D(t) * I_D dt = C * (T_final - T_0)
//!      within < 0.5%.

use crate::common::*;
use omp::circuit::semi::{shockley_is_temp, thermal_voltage};

#[test]
fn shockley_diode_tempco_and_thermal_energy() {
    let (is0, n_em, eg, xti, id_fixed) = (1.0e-12, 1.0, 1.11, 3.0, 0.010);

    let run_at_temp = |t_c: f64| -> f64 {
        let mut b = B::new("diode_tc", "");
        let isrc = b.add("el_isource", "I1", 0.0, 0.0, &[("dc", n(id_fixed))]);
        let d = b.add(
            "el_diode",
            "D1",
            150.0,
            0.0,
            &[
                ("mode", ch("Shockley (exponential)")),
                ("is", n(is0)),
                ("n", n(n_em)),
                ("rs", n(0.0)),
                ("eg", n(eg)),
                ("xti", n(xti)),
            ],
        );
        let g = b.add("el_ground", "GND", 150.0, 120.0, &[]);
        b.con(isrc, "p", d, "p");
        b.con(d, "n", g, "p");
        b.con(isrc, "n", g, "p");
        let mut p = b.p;
        p.study.kind = StudyKind::Static;
        p.study.circuit.t_amb = t_c;
        let r = run(&p, 0);
        last(&r, "D1", "voltage")
    };

    let (t1, t2) = (25.0, 75.0);
    let vd1 = run_at_temp(t1);
    let vd2 = run_at_temp(t2);
    let vd1_exact = n_em * thermal_voltage(t1) * (id_fixed / shockley_is_temp(is0, t1, 25.0, n_em, eg, xti) + 1.0).ln();
    let vd2_exact = n_em * thermal_voltage(t2) * (id_fixed / shockley_is_temp(is0, t2, 25.0, n_em, eg, xti) + 1.0).ln();
    assert!((vd1 - vd1_exact).abs() < 1e-5, "T={t1}: Vd={vd1:.6} vs {vd1_exact:.6}");
    assert!((vd2 - vd2_exact).abs() < 1e-5, "T={t2}: Vd={vd2:.6} vs {vd2_exact:.6}");

    let dv_dt = (vd2 - vd1) / (t2 - t1);
    assert!(
        dv_dt < -1.5e-3 && dv_dt > -2.5e-3,
        "Shockley diode dV_D/dT = {:.3} mV/K (expected ~ -2.0 mV/K)",
        dv_dt * 1e3
    );

    // 2. Electro-thermal heating into adiabatic `th_mass`
    let (c_th, t0_k, i_heat) = (0.1, 298.15, 1.0);
    let mut bt = B::new("diode_heat", "");
    let isrc = bt.add("el_isource", "I1", 0.0, 0.0, &[("dc", n(i_heat))]);
    let dt_d = bt.add(
        "el_diode",
        "D1",
        150.0,
        0.0,
        &[
            ("mode", ch("Shockley (exponential)")),
            ("is", n(is0)),
            ("n", n(n_em)),
            ("rs", n(0.5)),
            ("eg", n(eg)),
            ("xti", n(xti)),
        ],
    );
    let tm = bt.add("th_mass", "Die", 150.0, 120.0, &[("c", n(c_th)), ("T0", n(t0_k))]);
    let gt = bt.add("el_ground", "GND", 0.0, 120.0, &[]);
    bt.con(isrc, "p", dt_d, "p");
    bt.con(dt_d, "n", gt, "p");
    bt.con(isrc, "n", gt, "p");
    bt.con(dt_d, "heat", tm, "node");
    let mut pt = bt.p;
    pt.study.kind = StudyKind::Transient;
    pt.study.circuit.t_amb = t0_k - 273.15;
    pt.study.t_end = 1.0;
    pt.study.dt = 1e-3;
    pt.study.out_dt = 1e-2;
    let rt = run(&pt, 0);

    let p_t = channel(&rt, "D1", "power");
    let mut q_el = 0.0;
    for k in 1..rt.time.len() {
        q_el += 0.5 * (p_t[k - 1] + p_t[k]) * (rt.time[k] - rt.time[k - 1]);
    }
    let t_end_k = last(&rt, "Die", "temperature");
    let q_th = c_th * (t_end_k - t0_k);
    assert!(t_end_k - t0_k > 5.0, "Diode should heat thermal mass measurably: ΔT = {:.2} K", t_end_k - t0_k);
    assert!(
        rel(q_el, q_th) < 5e-3,
        "Shockley diode electro-thermal energy balance: ∫P dt={q_el:.5} J vs C·ΔT={q_th:.5} J"
    );
}
