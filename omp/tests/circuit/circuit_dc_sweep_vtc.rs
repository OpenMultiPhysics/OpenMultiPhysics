//! End-to-end `StudyKind::DcSweep` study test:
//!   1. Primary sweep on CMOS inverter (`Vin.dc` swept 0 -> 1.8 V in 19 steps):
//!      emits sorted `Curve` records in `CaseResult::curves` (`Vout` vs `Vin`), monotonically
//!      decreasing from ~1.8 V to ~0 V and crossing ~0.9 V near midpoint.
//!   2. Nested primary + secondary sweep (`Vds.dc` swept 0 -> 1.8 V for `Vgs.dc` in
//!      `[0.6, 1.0, 1.4, 1.8]` V on `el_nmos`): emits 4 labeled `Ids` family curves strictly
//!      ordered by V_GS.

use crate::common::*;

#[test]
fn dc_sweep_vtc_and_nested_iv_family() {
    // 1. CMOS inverter VTC primary sweep
    let mut bi = B::new("vtc_sweep", "");
    let vdd = bi.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    let vin = bi.add("el_vsource", "Vin", 0.0, 100.0, &[("dc", n(0.0))]);
    let mp = bi.add("el_pmos", "MP", 150.0, 40.0, &[("preset", ch("Generic 180 nm PMOS")), ("w", n(3e-6))]);
    let mn = bi.add("el_nmos", "MN", 150.0, 140.0, &[("preset", ch("Generic 180 nm NMOS")), ("w", n(1e-6))]);
    let vm = bi.add("el_voltmeter", "Vout", 280.0, 90.0, &[]);
    let gi = bi.add("el_ground", "GND", 150.0, 220.0, &[]);
    bi.con(vdd, "p", mp, "s");
    bi.con(vdd, "p", mp, "b");
    bi.con(mp, "d", mn, "d");
    bi.con(mp, "g", vin, "p");
    bi.con(mn, "g", vin, "p");
    bi.con(mn, "s", gi, "p");
    bi.con(mn, "b", gi, "p");
    bi.con(vm, "p", mp, "d");
    bi.con(vm, "n", gi, "p");
    bi.con(vdd, "n", gi, "p");
    bi.con(vin, "n", gi, "p");

    let mut pi = bi.p;
    pi.study.kind = StudyKind::DcSweep;
    pi.study.dc_sweep.primary_comp = "Vin".into();
    pi.study.dc_sweep.primary_attr = "dc".into();
    pi.study.dc_sweep.start = 0.0;
    pi.study.dc_sweep.stop = 1.8;
    pi.study.dc_sweep.steps = 19;
    let ri = run(&pi, 0);

    let vtc = ri.curves.iter().find(|c| c.comp == "Vout" && c.name == "voltage").expect("Vout VTC curve");
    assert_eq!(vtc.x.len(), 19);
    assert!(vtc.x.windows(2).all(|w| w[1] > w[0]), "x grid must be strictly increasing");
    assert!(vtc.y[0] > 1.79 && *vtc.y.last().unwrap() < 0.01, "VTC endpoints: {:?}", (vtc.y[0], vtc.y.last()));
    assert!(vtc.y.windows(2).all(|w| w[1] <= w[0] + 1e-9), "CMOS VTC must be monotonically decreasing");

    // 2. Nested I_D - V_DS family sweep
    let mut bn = B::new("nmos_family", "");
    let vds = bn.add("el_vsource", "Vds", 200.0, 0.0, &[("dc", n(0.0))]);
    let vgs = bn.add("el_vsource", "Vgs", 0.0, 100.0, &[("dc", n(0.6))]);
    let m1 = bn.add("el_nmos", "M1", 120.0, 60.0, &[("preset", ch("Generic 180 nm NMOS"))]);
    let gn = bn.add("el_ground", "GND", 120.0, 180.0, &[]);
    bn.con(vds, "p", m1, "d");
    bn.con(vgs, "p", m1, "g");
    bn.con(m1, "s", gn, "p");
    bn.con(m1, "b", gn, "p");
    bn.con(vds, "n", gn, "p");
    bn.con(vgs, "n", gn, "p");

    let mut pn = bn.p;
    pn.study.kind = StudyKind::DcSweep;
    pn.study.dc_sweep.primary_comp = "Vds".into();
    pn.study.dc_sweep.primary_attr = "dc".into();
    pn.study.dc_sweep.start = 0.0;
    pn.study.dc_sweep.stop = 1.8;
    pn.study.dc_sweep.steps = 10;
    pn.study.dc_sweep.secondary_enabled = true;
    pn.study.dc_sweep.secondary_comp = "Vgs".into();
    pn.study.dc_sweep.secondary_attr = "dc".into();
    pn.study.dc_sweep.secondary_values = vec![0.6, 1.0, 1.4, 1.8];
    let rn = run(&pn, 0);

    let id_curves: Vec<&omp::run::Curve> = rn
        .curves
        .iter()
        .filter(|c| c.comp == "M1" && c.name.starts_with("Ids"))
        .collect();
    assert_eq!(id_curves.len(), 4, "Expected 4 nested Ids curves, got {}", id_curves.len());
    for w in id_curves.windows(2) {
        let y_lo = *w[0].y.last().unwrap();
        let y_hi = *w[1].y.last().unwrap();
        assert!(y_hi > y_lo, "Higher Vgs curve must carry more current: {y_hi} vs {y_lo}");
    }
}
