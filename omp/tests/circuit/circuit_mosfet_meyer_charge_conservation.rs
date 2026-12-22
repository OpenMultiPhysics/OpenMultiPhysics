//! Ward-Dutton / EKV MOSFET terminal charge conservation:
//!   1. At every terminal bias [V_D, V_G, V_S, V_B] and temperature, total terminal charges satisfy
//!        Q_D + Q_G + Q_S + Q_B = 0
//!      identically (to machine precision < 1e-22 C), and capacitance rows/columns sum to zero.
//!   2. Switched-capacitor sampling circuit (`el_clock` driving `el_nmos` pass gate between
//!      V_in = 1.2 V and initially discharged C_hold = 100 fF with a 1 GΩ DC-leakage path,
//!      bootstrapped gate drive v_hi = 2.2 V so EKV pinch-off V_P = 1.49 V > V_in and body-effect
//!      threshold V_th(V_SB = 1.2 V) = 0.67 V leaves V_hi - V_th = 1.53 V > V_in) run for 1000
//!      clock cycles at 1 GHz (`dt = 25 ps`, `t_end = 1 µs` — pure-circuit sub-ns stepping!)
//!      genuinely charges C_hold from 0 V and settles cleanly to V_hold ≈ V_in = 1.2 V without
//!      charge-pumping drift: |V_hold - V_in| and |Q_hold - C_hold * V_in| are bounded by 1.5 times the closed-form
//!      injection estimate (gate-source overlap feedthrough plus half the channel charge, about 9 + 6 mV; observed 13.4 mV)
//!      and negative (charge is removed from the hold node).

use crate::common::*;
use omp::circuit::semi::EkvmosParams;

#[test]
fn mosfet_ward_dutton_charge_conservation() {
    // 1. Direct evaluation across subthreshold, linear, saturation, and reverse-bias regions
    let p_nmos = EkvmosParams::nmos_180nm();
    let p_pmos = EkvmosParams::pmos_180nm();
    for params in [&p_nmos, &p_pmos] {
        for vd in [0.0, 0.3, 0.9, 1.8] {
            for vg in [0.0, 0.45, 0.9, 1.8] {
                for vb in [0.0, -0.5] {
                    let ev = params.eval([vd, vg, 0.0, vb], 25.0);
                    let q_sum: f64 = ev.q.iter().sum();
                    assert!(q_sum.abs() < 1e-22, "Q_sum = {q_sum:.3e} C != 0 at v=[{vd},{vg},0,{vb}]");
                    for col in 0..4 {
                        let c_col_sum: f64 = (0..4).map(|row| ev.cap[row][col]).sum();
                        assert!(c_col_sum.abs() < 1e-20, "Cap col {col} sum = {c_col_sum:.3e} F != 0");
                    }
                }
            }
        }
    }

    // 2. 1000-cycle switched-capacitor gate-toggle transient at 1 GHz (dt = 25 ps)
    let c_hold = 100.0e-15;
    let v_in = 1.2;
    let mut b = B::new("sc_charge_cons", "");
    let vin = b.add("el_vsource", "Vin", 0.0, 0.0, &[("dc", n(v_in))]);
    let clk = b.add(
        "el_clock",
        "CLK",
        0.0,
        120.0,
        &[
            ("freq", n(1.0e9)),
            ("duty", n(0.5)),
            ("v_lo", n(0.0)),
            ("v_hi", n(2.2)),
            ("tr", n(50.0e-12)),
            ("tf", n(50.0e-12)),
        ],
    );
    let sw = b.add(
        "el_nmos",
        "Mpass",
        150.0,
        50.0,
        &[("preset", ch("Generic 180 nm NMOS")), ("w", n(2e-6)), ("l", n(180e-9))],
    );
    let cap = b.add("el_capacitor", "Chold", 300.0, 50.0, &[("c", n(c_hold)), ("ic", n(0.0))]);
    let r_dc = b.add("el_resistor", "Rleak", 300.0, 150.0, &[("r", n(1e9))]);
    let gnd = b.add("el_ground", "GND", 150.0, 220.0, &[]);
    b.con(vin, "p", sw, "d");
    b.con(clk, "out", sw, "g");
    b.con(sw, "s", cap, "p");
    b.con(cap, "p", r_dc, "p");
    b.con(sw, "b", gnd, "p");
    b.con(cap, "n", gnd, "p");
    b.con(r_dc, "n", gnd, "p");
    b.con(vin, "n", gnd, "p");
    b.con(clk, "vss", gnd, "p");

    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1.0e-6; // 1000 cycles at 1 GHz
    p.study.dt = 25.0e-12;
    p.study.out_dt = 10.0e-9;
    let r = run(&p, 0);

    let v_ch = channel(&r, "Chold", "voltage");
    // At t = 0 (dc_init = false), applying Vin = 1.2 V to Mpass drain during the initial
    // 25 ps companion solve induces ~-0.29 mV of drain-to-source capacitive charge coupling
    // into the 100 fF discharged capacitor (< 0.1% of the 1.2 V target swing).
    assert!(v_ch[0].abs() < 1e-3, "Chold must start discharged near 0 V (|v0| < 1 mV), got {} V", v_ch[0]);
    let v_hold = *v_ch.last().unwrap();
    let q_hold = c_hold * v_hold;
    let q_ref = c_hold * v_in;
    // Expected hold-voltage error after the gate falls, from two closed-form contributions (both lower V_hold):
    //  * gate-source overlap feedthrough: dV_ov = C_ov * (v_hi - v_lo) / (C_ov + C_hold), C_ov = cgso * W
    //    (the gate-drain overlap sits on the ideal source Vin and does not load the hold node);
    //  * channel charge: Q_ch = W L C_ox (v_hi - V_in - V_th(V_sb = V_in)) with the body-effect threshold
    //    V_th = V_th0 + gamma (sqrt(2 phi_F + V_sb) - sqrt(2 phi_F)); about half of it flows to the hold node
    //    during the 50 ps fall (the channel resistance times C_hold is longer than the fall time).
    // Observed (-13.4 mV against the estimate -14.7 mV): the bound is 1.5 x the estimate and the sign is negative
    // (both contributions remove charge from the hold node). Between the clock edges a 1 GOhm leak changes V_hold
    // by < 10 uV. The estimate uses the parameter set of the `el_nmos` preset (cgso = 2e-10 F/m, tox = 4 nm).
    let spec = EkvmosParams::nmos_180nm();
    let (w_sw, l_sw, v_hi, v_lo) = (2.0e-6, 180.0e-9, 2.2, 0.0);
    let cox = 3.9 * 8.854_187_817e-12 / spec.tox;
    let c_ov = spec.cgso * w_sw;
    let dv_ov = c_ov * (v_hi - v_lo) / (c_ov + c_hold);
    let vth_sb = spec.vth0 + spec.gamma * ((2.0 * spec.phi_f + v_in).sqrt() - (2.0 * spec.phi_f).sqrt());
    let q_ch = w_sw * l_sw * cox * (v_hi - v_in - vth_sb).max(0.0);
    let dv_ch = 0.5 * q_ch / c_hold;
    let dv_est = dv_ov + dv_ch;
    crate::common::measure("meyer_dv_hold", v_hold - v_in, -dv_est);
    crate::common::measure("meyer_dq_hold", q_hold - q_ref, -dv_est * c_hold);
    assert!(
        v_hold < v_in && (v_hold - v_in).abs() < 1.5 * dv_est,
        "1000-cycle switched-cap V_hold={v_hold:.4} V vs Vin={v_in:.4} V (dV must be in (-{:.4}, 0) V)",
        1.5 * dv_est
    );
    assert!(
        q_hold < q_ref && (q_hold - q_ref).abs() < 1.5 * dv_est * c_hold,
        "1000-cycle switched-cap Q_hold={q_hold:.4e} C vs C*Vin={q_ref:.4e} C (Vhold={v_hold:.4} V, bound {:.2e} C)",
        1.5 * dv_est * c_hold
    );
}
