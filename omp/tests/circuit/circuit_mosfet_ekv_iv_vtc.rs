//! EKV v2.6 MOSFET I-V, subthreshold slope, and CMOS inverter switching threshold:
//!   1. Long-channel quadratic saturation (θ = 0, η_DIBL = 0, γ = 0, v_sat = 1e12 m/s, t_ox = 10 nm,
//!      μ_0 = 0.05 m²/(V·s), W = 10 µm, L = 2 µm, V_th0 = 0.5 V, λ = 0.02 V^-1):
//!        I_DS = 0.5 * μ_0 * C_ox * (W/L) * (V_GS - V_th0)^2 * (1 + λ V_DS),
//!      where C_ox = 3.9 * ε_0 / t_ox = 3.45311e-3 F/m². Checked to < 1% in strong inversion.
//!   2. Subthreshold slope S = dV_GS / d(log10 I_D) = n * φ_t * ln(10) at T = 25 °C
//!      (φ_t = 25.6926 mV, γ = 0.42 V^0.5, 2φ_F = 0.7 V -> n ≈ 1 + γ/(2*sqrt(φ_F)) ≈ 1.251,
//!       S ≈ 74.0 mV/dec). Checked to < 2%.
//!   3. Matched CMOS inverter (W_p/W_n = μ_n/μ_p = 3.0, V_th,n = 0.45 V, V_th,p = -0.45 V,
//!      V_DD = 1.8 V): switching threshold V_M = V_DD / 2 = 0.90 V within < 5 mV.

use crate::common::*;
use omp::circuit::semi::{EkvmosParams, thermal_voltage};

#[test]
fn mosfet_ekv_iv_subthreshold_and_cmos_vtc() {
    // 1. Long-channel quadratic saturation via `DcSweep`
    let (w, l, tox, mu0, vth0, lambda) = (10e-6, 2e-6, 10e-9, 0.05, 0.5, 0.02);
    let cox = 3.9 * 8.854_187_817e-12 / tox;
    let k_n = mu0 * cox * (w / l);

    let mut b = B::new("nmos_iv", "");
    let vds = b.add("el_vsource", "Vds", 200.0, 0.0, &[("dc", n(1.8))]);
    let vgs = b.add("el_vsource", "Vgs", 0.0, 100.0, &[("dc", n(1.5))]);
    let custom_nmos = ("el_nmos", "preset", "Custom"); // the model receives exactly this row
    let m1 = b.add(
        custom_nmos.0,
        "M1",
        100.0,
        50.0,
        &[
            (custom_nmos.1, ch(custom_nmos.2)),
            ("w", n(w)),
            ("l", n(l)),
            ("vth0", n(vth0)),
            ("mu0", n(mu0)),
            ("tox", n(tox)),
            ("gamma", n(0.0)),
            ("phi_f", n(0.7)),
            ("lambda", n(lambda)),
            ("vsat", n(1e12)),
            ("theta", n(0.0)),
            ("dibl", n(0.0)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 100.0, 200.0, &[]);
    b.con(vds, "p", m1, "d");
    b.con(vgs, "p", m1, "g");
    b.con(m1, "s", gnd, "p");
    b.con(m1, "b", gnd, "p");
    b.con(vds, "n", gnd, "p");
    b.con(vgs, "n", gnd, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::DcSweep;
    p.study.dc_sweep.primary_comp = "Vgs".into();
    p.study.dc_sweep.primary_attr = "dc".into();
    p.study.dc_sweep.start = 1.0;
    p.study.dc_sweep.stop = 1.8;
    p.study.dc_sweep.steps = 9;
    let r = run(&p, 0);

    let curve = r.curves.iter().find(|c| c.comp == "M1" && c.name == "Ids").expect("M1 Ids curve");
    for (&vg_val, &id_sim) in curve.x.iter().zip(&curve.y) {
        let id_quad = 0.5 * k_n * (vg_val - vth0).powi(2) * (1.0 + lambda * 1.8);
        assert!(rel(id_sim, id_quad) < 0.01, "Vgs={vg_val}: Ids={id_sim:.6e} A vs quadratic {id_quad:.6e} A");
    }

    // 2. Subthreshold slope S = dVgs / d(log10 Id) with non-zero body factor γ = 0.42
    let mut bs = B::new("nmos_subth", "");
    let vds_s = bs.add("el_vsource", "Vds", 200.0, 0.0, &[("dc", n(1.0))]);
    let vgs_s = bs.add("el_vsource", "Vgs", 0.0, 100.0, &[("dc", n(0.2))]);
    let ms = bs.add(
        "el_nmos",
        "Msub",
        100.0,
        50.0,
        &[("preset", ch("Generic 180 nm NMOS")), ("w", n(1e-6)), ("l", n(1e-6)), ("vth0", n(0.50))],
    );
    let gs = bs.add("el_ground", "GND", 100.0, 200.0, &[]);
    bs.con(vds_s, "p", ms, "d");
    bs.con(vgs_s, "p", ms, "g");
    bs.con(ms, "s", gs, "p");
    bs.con(ms, "b", gs, "p");
    bs.con(vds_s, "n", gs, "p");
    bs.con(vgs_s, "n", gs, "p");
    let mut ps = bs.p;
    ps.study.kind = StudyKind::DcSweep;
    ps.study.dc_sweep.primary_comp = "Vgs".into();
    ps.study.dc_sweep.primary_attr = "dc".into();
    ps.study.dc_sweep.start = 0.05;
    ps.study.dc_sweep.stop = 0.25;
    ps.study.dc_sweep.steps = 5;
    let rs = run(&ps, 0);

    let sub_c = rs.curves.iter().find(|c| c.comp == "Msub" && c.name == "Ids").expect("Msub Ids curve");
    let s_meas = (sub_c.x[4] - sub_c.x[0]) / (sub_c.y[4].log10() - sub_c.y[0].log10());
    // Compute exact local slope factor n from EkvmosParams at midpoint Vgs = 0.15 V
    let mut ep = EkvmosParams::nmos_180nm();
    ep.w = 1e-6;
    ep.l = 1e-6;
    ep.vth0 = 0.50;
    let ev_mid = ep.eval([1.0, 0.15, 0.0, 0.0], 25.0);
    let s_exact = ev_mid.n_slope * thermal_voltage(25.0) * 10.0_f64.ln();
    assert!(
        rel(s_meas, s_exact) < 0.02,
        "Subthreshold slope S={:.2} mV/dec vs n·φ_t·ln(10)={:.2} mV/dec (n={:.3})",
        s_meas * 1e3,
        s_exact * 1e3,
        ev_mid.n_slope
    );

    // 3. Matched CMOS inverter switching threshold V_M = V_DD / 2 = 0.90 V
    // Long-channel matched k_p = k_n (μ_n/μ_p = 3 -> W_p/W_n = 3) with V_thn = -V_thp = 0.45 V
    let mut bi = B::new("cmos_inv_vtc", "");
    let vdd = bi.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    let vin = bi.add("el_vsource", "Vin", 0.0, 100.0, &[("dc", n(0.9))]);
    let custom_pmos = ("el_pmos", "preset", "Custom"); // the model receives exactly this row
    let mp = bi.add(
        custom_pmos.0,
        "MP",
        150.0,
        40.0,
        &[
            (custom_pmos.1, ch(custom_pmos.2)),
            ("w", n(3e-6)),
            ("l", n(1e-6)),
            ("vth0", n(-0.45)),
            ("mu0", n(0.015)),
            ("tox", n(4e-9)),
            ("gamma", n(0.42)),
            ("phi_f", n(0.7)),
            ("lambda", n(0.05)),
            ("vsat", n(1e12)),
            ("theta", n(0.0)),
            ("dibl", n(0.0)),
        ],
    );
    let mn = bi.add(
        "el_nmos",
        "MN",
        150.0,
        160.0,
        &[
            ("preset", ch("Custom")),
            ("w", n(1e-6)),
            ("l", n(1e-6)),
            ("vth0", n(0.45)),
            ("mu0", n(0.045)),
            ("tox", n(4e-9)),
            ("gamma", n(0.42)),
            ("phi_f", n(0.7)),
            ("lambda", n(0.05)),
            ("vsat", n(1e12)),
            ("theta", n(0.0)),
            ("dibl", n(0.0)),
        ],
    );
    let vm_probe = bi.add("el_voltmeter", "Vout", 280.0, 100.0, &[]);
    let gi = bi.add("el_ground", "GND", 150.0, 250.0, &[]);
    bi.con(vdd, "p", mp, "s");
    bi.con(vdd, "p", mp, "b");
    bi.con(mp, "d", mn, "d");
    bi.con(mp, "g", vin, "p");
    bi.con(mn, "g", vin, "p");
    bi.con(mn, "s", gi, "p");
    bi.con(mn, "b", gi, "p");
    bi.con(vm_probe, "p", mp, "d");
    bi.con(vm_probe, "n", gi, "p");
    bi.con(vdd, "n", gi, "p");
    bi.con(vin, "n", gi, "p");
    let mut pi = bi.p;
    pi.study.kind = StudyKind::Static;
    let ri = run(&pi, 0);
    let v_out_mid = last(&ri, "Vout", "voltage");
    assert!(
        (v_out_mid - 0.90).abs() < 0.005,
        "Matched CMOS inverter Vout(0.90 V) = {v_out_mid:.4} V vs V_M = 0.9000 V"
    );
}
