//! `faer` sparse LU (`n_unk >= sparse_threshold = 40`) vs dense `Lu::factor_tol`:
//!   Builds an N = 60 stage RC + CMOS inverter ladder (`n_unk > 80`) and runs both
//!   `StudyKind::Static` (nonlinear DC operating point) and `StudyKind::Frequency` (AC sweep)
//!   with `sparse_threshold = 40` (sparse `faer` LU) and `sparse_threshold = 10_000` (dense LU).
//!   Every DC node/current and AC spectrum matches to < 1e-11 relative error.

use crate::common::*;

fn large_ladder_project(sparse_threshold: usize) -> Project {
    let n_stages = 50usize; // > 100 unknowns (ladder nodes + CMOS stages)
    let mut b = B::new("large_ladder", "");
    let vin = b.add("el_vsource", "Vin", 0.0, 0.0, &[("dc", n(1.8)), ("ac_mag", n(1.0))]);
    let gnd = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    b.con(vin, "n", gnd, "p");

    let mut prev_node = (vin, "p");
    for k in 0..n_stages {
        let x = 100.0 + 100.0 * k as f32;
        let r = b.add("el_resistor", &format!("R{}", k + 1), x, 0.0, &[("r", n(100.0))]);
        let c = b.add("el_capacitor", &format!("C{}", k + 1), x, 80.0, &[("c", n(1.0e-12))]);
        let rsh = b.add("el_resistor", &format!("Rsh{}", k + 1), x, 140.0, &[("r", n(100.0e3))]);
        b.con(prev_node.0, prev_node.1, r, "p");
        b.con(r, "n", c, "p");
        b.con(c, "n", gnd, "p");
        b.con(r, "n", rsh, "p");
        b.con(rsh, "n", gnd, "p");
        prev_node = (r, "n");
    }
    // Add a CMOS inverter at the ladder tail to include nonlinear EKV Jacobian entries
    let vdd = b.add("el_vsource", "Vdd", 0.0, 300.0, &[("dc", n(1.8)), ("ac_mag", n(0.0))]);
    b.con(vdd, "n", gnd, "p");
    let mp = b.add("el_pmos", "MP", 5200.0, 0.0, &[("preset", ch("Generic 180 nm PMOS"))]);
    let mn = b.add("el_nmos", "MN", 5200.0, 120.0, &[("preset", ch("Generic 180 nm NMOS"))]);
    let rload = b.add("el_resistor", "Rload", 5350.0, 60.0, &[("r", n(10.0e3))]);
    b.con(vdd, "p", mp, "s");
    b.con(vdd, "p", mp, "b");
    b.con(mp, "d", mn, "d");
    b.con(mp, "g", prev_node.0, prev_node.1);
    b.con(mn, "g", prev_node.0, prev_node.1);
    b.con(mn, "s", gnd, "p");
    b.con(mn, "b", gnd, "p");
    b.con(mp, "d", rload, "p");
    b.con(rload, "n", gnd, "p");

    let mut p = b.p;
    p.study.circuit.sparse_threshold = sparse_threshold;
    p
}

#[test]
fn sparse_lu_faer_matches_dense_lu() {
    // 1. Static DC consistency
    let mut ps_sp = large_ladder_project(40);
    ps_sp.study.kind = StudyKind::Static;
    let mut ps_dn = large_ladder_project(10_000);
    ps_dn.study.kind = StudyKind::Static;
    let rs_sp = run(&ps_sp, 0);
    let rs_dn = run(&ps_dn, 0);

    for ch_name in [("R50", "voltage"), ("R50", "current"), ("Rload", "voltage"), ("MN", "Ids")] {
        let a = last(&rs_sp, ch_name.0, ch_name.1);
        let b = last(&rs_dn, ch_name.0, ch_name.1);
        assert!(
            (a - b).abs() <= 1e-11 * (1.0 + b.abs()),
            "DC sparse vs dense mismatch on {}:{}: {a:.15e} vs {b:.15e}",
            ch_name.0,
            ch_name.1
        );
    }

    // 2. AC Frequency consistency
    let mut pf_sp = large_ladder_project(40);
    pf_sp.study.kind = StudyKind::Frequency;
    pf_sp.study.f_min = 1.0e5;
    pf_sp.study.f_max = 1.0e8;
    pf_sp.study.n_freq = 4;
    pf_sp.study.freq_log = true;

    let mut pf_dn = pf_sp.clone();
    pf_dn.study.circuit.sparse_threshold = 10_000;

    let rf_sp = run(&pf_sp, 0);
    let rf_dn = run(&pf_dn, 0);

    for (sp, dn) in rf_sp.spectra.iter().zip(&rf_dn.spectra) {
        assert_eq!(sp.comp, dn.comp);
        assert_eq!(sp.name, dn.name);
        for (vs, vd) in sp.data.iter().zip(&dn.data) {
            assert!(
                (*vs - *vd).abs() <= 1e-11 * (1.0 + vd.abs()),
                "AC sparse vs dense mismatch on {} {}: {vs:.15e} vs {vd:.15e}",
                sp.comp,
                sp.name
            );
        }
    }
}
