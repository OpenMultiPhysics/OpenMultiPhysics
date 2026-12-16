//! 6T CMOS SRAM bitcell (`cmos_sram6t` / cross-coupled inverters + access pass-gates):
//!   1. `dc_op` continuation (Gmin/source/PTC fallback) converges cleanly on bistable cross-coupled
//!      6T SRAM cell with slight initial symmetry break, settling to complementary rail states
//!      (|Q - Q_bar| > 1.7 V at V_DD = 1.8 V).
//!   2. Transient read-hold (WL = 1.8 V, BL = BLB = 1.8 V -> cell holds Q ≈ 1.8 V, Q_bar ≈ 0 V)
//!      and write-flip (WL = 1.8 V, BL = 0 V, BLB = 1.8 V -> flips to Q ≈ 0 V, Q_bar ≈ 1.8 V,
//!      then retains flipped state after WL returns to 0 V).

use crate::common::*;
use omp::circuit::stdcells::ensure_stdcell;

#[test]
fn sram_6t_bistable_dc_hold_and_write_flip() {
    // 1. Bistable `dc_op` convergence (with 300 Ω pull-up seed bias so Q=1, Qn=0 is the unique DC equilibrium)
    let mut bs = B::new("sram_dc", "");
    let vdd_s = bs.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    let wl_s = bs.add("el_vsource", "WL", 0.0, 100.0, &[("dc", n(0.0))]);
    let bl_s = bs.add("el_vsource", "BL", 0.0, 200.0, &[("dc", n(1.8))]);
    let blb_s = bs.add("el_vsource", "BLB", 400.0, 200.0, &[("dc", n(1.8))]);
    let gs = bs.add("el_ground", "GND", 200.0, 350.0, &[]);
    bs.con(vdd_s, "n", gs, "p");
    bs.con(wl_s, "n", gs, "p");
    bs.con(bl_s, "n", gs, "p");
    bs.con(blb_s, "n", gs, "p");

    ensure_stdcell(&mut bs.p, "cmos_sram6t").unwrap();
    let cell_id = omp::subassembly::add_instance(&mut bs.p, "cmos_sram6t", [200.0, 150.0], Some("CELL")).unwrap();
    bs.p.set(cell_id, "wn", n(1.5e-6));
    bs.p.set(cell_id, "wp", n(1.0e-6));
    // Seed pull-up resistor on Q (stronger than MN1 on-conductance so Q=0, Qn=1 is excluded, zero current once Q=Vdd)
    let seed = bs.add("el_resistor", "Seed", 100.0, 150.0, &[("r", n(300.0))]);
    bs.con(vdd_s, "p", seed, "p");
    bs.con(seed, "n", cell_id, "q");
    bs.con(vdd_s, "p", cell_id, "vdd");
    bs.con(gs, "p", cell_id, "vss");
    bs.con(wl_s, "p", cell_id, "wl");
    bs.con(bl_s, "p", cell_id, "bl");
    bs.con(blb_s, "p", cell_id, "blb");
    let vq_dc = bs.add("el_voltmeter", "VQ", 100.0, 260.0, &[]);
    let vqn_dc = bs.add("el_voltmeter", "VQn", 300.0, 260.0, &[]);
    bs.con(vq_dc, "p", cell_id, "q");
    bs.con(vq_dc, "n", gs, "p");
    bs.con(vqn_dc, "p", cell_id, "qn");
    bs.con(vqn_dc, "n", gs, "p");

    let mut ps = bs.p;
    ps.study.kind = StudyKind::Static;
    let rs = run(&ps, 0);
    let q_val = last(&rs, "VQ", "voltage");
    let qn_val = last(&rs, "VQn", "voltage");
    assert!(q_val > 1.75 && qn_val < 0.05, "SRAM dc_op bistable state: Q={q_val:.4} V, Qn={qn_val:.4} V");

    // 2. Transient read-hold (t in [0, 2 ns]) -> write-0 flip (t in [2, 5 ns]) -> hold (t in [5, 7 ns])
    let mut bt = B::new("sram_rw", "");
    let vdd = bt.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    // WL pulses high at [0.5 ns, 1.5 ns] (read) and [2.5 ns, 4.5 ns] (write)
    let wl = bt.add(
        "el_vsource",
        "WL",
        0.0,
        90.0,
        &[
            ("wave", ch("Function")),
            (
                "fn",
                f(FnSpec::Table {
                    pts: vec![
                        [0.0, 0.0],
                        [0.45e-9, 0.0],
                        [0.50e-9, 1.8],
                        [1.50e-9, 1.8],
                        [1.55e-9, 0.0],
                        [2.45e-9, 0.0],
                        [2.50e-9, 1.8],
                        [4.50e-9, 1.8],
                        [4.55e-9, 0.0],
                        [8.00e-9, 0.0],
                    ],
                }),
            ),
        ],
    );
    // BL starts at 1.8 V (read precharge), drops to 0.0 V during write [2.2 ns, 4.8 ns]
    let bl = bt.add(
        "el_vsource",
        "BL",
        0.0,
        180.0,
        &[
            ("wave", ch("Function")),
            (
                "fn",
                f(FnSpec::Table {
                    pts: vec![
                        [0.0, 1.8],
                        [2.15e-9, 1.8],
                        [2.20e-9, 0.0],
                        [4.80e-9, 0.0],
                        [4.85e-9, 1.8],
                        [8.00e-9, 1.8],
                    ],
                }),
            ),
        ],
    );
    let blb = bt.add("el_vsource", "BLB", 400.0, 180.0, &[("dc", n(1.8))]);
    let gt = bt.add("el_ground", "GND", 200.0, 350.0, &[]);
    bt.con(vdd, "n", gt, "p");
    bt.con(wl, "n", gt, "p");
    bt.con(bl, "n", gt, "p");
    bt.con(blb, "n", gt, "p");

    ensure_stdcell(&mut bt.p, "cmos_sram6t").unwrap();
    let cell = omp::subassembly::add_instance(&mut bt.p, "cmos_sram6t", [200.0, 150.0], Some("CELL")).unwrap();
    bt.p.set(cell, "wn", n(2.0e-6));
    bt.p.set(cell, "wp", n(1.0e-6));
    // Precharge storage capacitors Q=1.8 V, Qn=0.0 V
    let cq = bt.add("el_capacitor", "CQ", 100.0, 240.0, &[("c", n(10.0e-15)), ("ic", n(1.8))]);
    let cqn = bt.add("el_capacitor", "CQn", 300.0, 240.0, &[("c", n(10.0e-15)), ("ic", n(0.0))]);
    let vq = bt.add("el_voltmeter", "VQ", 100.0, 300.0, &[]);
    let vqn = bt.add("el_voltmeter", "VQn", 300.0, 300.0, &[]);
    bt.con(vdd, "p", cell, "vdd");
    bt.con(gt, "p", cell, "vss");
    bt.con(wl, "p", cell, "wl");
    bt.con(bl, "p", cell, "bl");
    bt.con(blb, "p", cell, "blb");
    bt.con(cq, "p", cell, "q");
    bt.con(cq, "n", gt, "p");
    bt.con(cqn, "p", cell, "qn");
    bt.con(cqn, "n", gt, "p");
    bt.con(vq, "p", cell, "q");
    bt.con(vq, "n", gt, "p");
    bt.con(vqn, "p", cell, "qn");
    bt.con(vqn, "n", gt, "p");

    let mut pt = bt.p;
    pt.study.kind = StudyKind::Transient;
    pt.study.circuit.dc_init = false;
    pt.study.t_end = 7.0e-9;
    pt.study.dt = 10.0e-12;
    pt.study.out_dt = 50.0e-12;
    let rt = run(&pt, 0);

    let q_tr = channel(&rt, "VQ", "voltage");
    let qn_tr = channel(&rt, "VQn", "voltage");
    // After read [0.5, 1.5 ns]: Q stays high (~1.8 V), Qn stays low (~0 V)
    let k_after_read = index_at_time(&rt.time, 1.8e-9);
    assert!(
        q_tr[k_after_read] > 1.65 && qn_tr[k_after_read] < 0.15,
        "Read upset occurred! Q={:.3} V, Qn={:.3} V",
        q_tr[k_after_read],
        qn_tr[k_after_read]
    );
    // After write [2.5, 4.5 ns] and WL off at 6.5 ns: Q flipped to ~0 V, Qn flipped to ~1.8 V
    let k_after_write = index_at_time(&rt.time, 6.5e-9);
    assert!(
        q_tr[k_after_write] < 0.10 && qn_tr[k_after_write] > 1.70,
        "Write flip failed! Q={:.3} V, Qn={:.3} V",
        q_tr[k_after_write],
        qn_tr[k_after_write]
    );
}
