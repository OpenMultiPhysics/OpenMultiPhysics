//! Gummel-Poon / Ebers-Moll NPN BJT and differential pair:
//!   1. Single `el_npn` forward-active characteristics (I_S = 1e-14 A, β_F = 100, V_AF = 100 V,
//!      I_KF = 0 disabled, zero ohmic R_B/R_C/R_E, N_F = 1):
//!        I_C = I_S * (exp(V_BE / φ_t) - 1) * (1 - V_BC / V_AF) = I_S * (exp(V_BE/φ_t) - 1) * (1 + V_CB/V_AF),
//!      matching < 0.5% (exact to solver tol ~1e-6).
//!   2. Matched NPN differential pair (I_EE = 1 mA tail current, R_C = 2 kΩ, V_CC = 5 V):
//!        I_C1 - I_C2 = α_F * I_EE * tanh(V_id / (2 φ_t)),
//!      where α_F = β_F / (β_F + 1), checked across V_id in [-0.10, +0.10] V (< 1%).
//!   3. AC small-signal differential gain (`StudyKind::Frequency`): at V_id = 0, each collector
//!      acquires g_m = I_C / φ_t, so |v_c1 / v_id| = 0.5 * g_m * R_C (when v_id applied differentially
//!      as +0.5 V_ac on Q1 base and -0.5 V_ac on Q2 base, or +1 V_ac on Q1 with Q2 AC-grounded:
//!      |v_out_diff / v_in| = g_m * R_C), matching < 1%.

use crate::common::*;
use omp::circuit::semi::thermal_voltage;

#[test]
fn bjt_ebers_moll_and_diff_pair() {
    let (is0, bf, vaf) = (1.0e-14, 100.0, 100.0);
    let vt = thermal_voltage(25.0);

    // 1. Single NPN forward-active I_C(V_BE, V_CE)
    let (vbe, vce) = (0.70, 3.0);
    let mut b1 = B::new("npn_iv", "");
    let vcc1 = b1.add("el_vsource", "Vcc", 200.0, 0.0, &[("dc", n(vce))]);
    let vbb1 = b1.add("el_vsource", "Vbe", 0.0, 100.0, &[("dc", n(vbe))]);
    let custom_npn = ("el_npn", "preset", "Custom"); // the model receives exactly this row
    let q1 = b1.add(
        custom_npn.0,
        "Q1",
        100.0,
        50.0,
        &[
            (custom_npn.1, ch(custom_npn.2)),
            ("is", n(is0)),
            ("bf", n(bf)),
            ("vaf", n(vaf)),
            ("ikf", n(0.0)),
            ("rb", n(0.0)),
            ("rc", n(0.0)),
            ("re", n(0.0)),
        ],
    );
    let g1 = b1.add("el_ground", "GND", 100.0, 200.0, &[]);
    b1.con(vcc1, "p", q1, "c");
    b1.con(vbb1, "p", q1, "b");
    b1.con(q1, "e", g1, "p");
    b1.con(vcc1, "n", g1, "p");
    b1.con(vbb1, "n", g1, "p");
    let mut p1 = b1.p;
    p1.study.kind = StudyKind::Static;
    let r1 = run(&p1, 0);

    let ic_sim = last(&r1, "Q1", "Ic");
    let ib_sim = last(&r1, "Q1", "Ib");
    let vbc = vbe - vce;
    let ic_exact = is0 * ((vbe / vt).exp() - 1.0) * (1.0 - vbc / vaf);
    let ib_exact = is0 * ((vbe / vt).exp() - 1.0) / bf;
    assert!(rel(ic_sim, ic_exact) < 5e-3, "NPN Ic={ic_sim:.6e} A vs Ebers-Moll+Early {ic_exact:.6e} A");
    assert!(rel(ib_sim, ib_exact) < 5e-3, "NPN Ib={ib_sim:.6e} A vs {ib_exact:.6e} A");

    // 2. Differential pair tanh transfer curve via DcSweep
    let (i_ee, r_c, v_cc) = (1.0e-3, 2.0e3, 5.0);
    let alpha_f = bf / (bf + 1.0);
    let mut bd = B::new("bjt_diff", "");
    let vcc = bd.add("el_vsource", "Vcc", 250.0, 0.0, &[("dc", n(v_cc)), ("ac_mag", n(0.0))]);
    let vbias = bd.add("el_vsource", "Vb2", 400.0, 150.0, &[("dc", n(0.0)), ("ac_mag", n(0.0))]);
    let vin = bd.add("el_vsource", "Vid", 0.0, 150.0, &[("dc", n(0.0)), ("ac_mag", n(1.0))]);
    let rc1 = bd.add("el_resistor", "Rc1", 150.0, 50.0, &[("r", n(r_c))]);
    let rc2 = bd.add("el_resistor", "Rc2", 350.0, 50.0, &[("r", n(r_c))]);
    let bjt_cfg = [
        ("preset", ch("Custom")),
        ("is", n(is0)),
        ("bf", n(bf)),
        ("vaf", n(0.0)), // disable Early for clean tanh check
        ("ikf", n(0.0)),
        ("rb", n(0.0)),
        ("rc", n(0.0)),
        ("re", n(0.0)),
        ("cje", n(0.0)),
        ("cjc", n(0.0)),
        ("tf", n(0.0)),
        ("tr", n(0.0)),
    ];
    let qd1 = bd.add("el_npn", "Q1", 150.0, 150.0, &bjt_cfg);
    let qd2 = bd.add("el_npn", "Q2", 350.0, 150.0, &bjt_cfg);
    let vee = bd.add("el_vsource", "Vee", 250.0, 320.0, &[("dc", n(-5.0)), ("ac_mag", n(0.0))]);
    let iee = bd.add("el_isource", "Iee", 250.0, 240.0, &[("dc", n(i_ee)), ("ac_mag", n(0.0))]);
    let gd = bd.add("el_ground", "GND", 250.0, 400.0, &[]);

    bd.con(vcc, "p", rc1, "p");
    bd.con(vcc, "p", rc2, "p");
    bd.con(rc1, "n", qd1, "c");
    bd.con(rc2, "n", qd2, "c");
    bd.con(vin, "p", qd1, "b");
    bd.con(vbias, "p", qd2, "b");
    bd.con(qd1, "e", iee, "n");
    bd.con(qd2, "e", iee, "n");
    bd.con(iee, "p", vee, "p");
    bd.con(vee, "n", gd, "p");
    bd.con(vcc, "n", gd, "p");
    bd.con(vin, "n", gd, "p");
    bd.con(vbias, "n", gd, "p");

    let mut pd = bd.p.clone();
    pd.study.kind = StudyKind::DcSweep;
    pd.study.dc_sweep.primary_comp = "Vid".into();
    pd.study.dc_sweep.primary_attr = "dc".into();
    pd.study.dc_sweep.start = -0.10;
    pd.study.dc_sweep.stop = 0.10;
    pd.study.dc_sweep.steps = 9;
    let rd = run(&pd, 0);

    let c1 = rd.curves.iter().find(|c| c.comp == "Q1" && c.name == "Ic").expect("Q1 Ic");
    let c2 = rd.curves.iter().find(|c| c.comp == "Q2" && c.name == "Ic").expect("Q2 Ic");
    for ((&vid, &ic1), &ic2) in c1.x.iter().zip(&c1.y).zip(&c2.y) {
        let diff_sim = ic1 - ic2;
        let diff_exact = alpha_f * i_ee * (vid / (2.0 * vt)).tanh();
        assert!(
            (diff_sim - diff_exact).abs() < 0.01 * i_ee,
            "Vid={vid:.3} V: Ic1-Ic2={diff_sim:.6e} A vs α·Iee·tanh(Vid/2Vt)={diff_exact:.6e} A"
        );
    }

    // 3. AC small-signal gain at Vid = 0: half-circuit gain |v_c1 / v_in| = 0.5 * g_m * R_C
    let mut pa = bd.p;
    pa.study.kind = StudyKind::Frequency;
    pa.study.f_min = 100.0;
    pa.study.f_max = 100.0;
    pa.study.n_freq = 1;
    let ra = run(&pa, 0);

    let rc1_v = ra.spectra.iter().find(|s| s.comp == "Rc1" && s.name == "voltage amplitude").expect("Rc1 AC voltage");
    let ic_q = 0.5 * alpha_f * i_ee;
    let gm = ic_q / vt;
    let gain_exact = 0.5 * gm * r_c;
    assert!(
        rel(rc1_v.data[0], gain_exact) < 0.01,
        "Diff-pair single-ended AC gain |vc1/vid|={:.4} vs 0.5·gm·Rc={gain_exact:.4}",
        rc1_v.data[0]
    );
}
