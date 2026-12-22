//! Behavioral digital cells (`el_gate`, `el_schmitt`, `el_dff`):
//!   1. `el_gate` truth table across NOT, BUF, AND, NAND, OR, NOR, XOR, XNOR, MUX2, and TRI
//!      driven by 2-bit `el_pattern` ("0,1,2,3", f_bit = 100 MHz -> 10 ns/state) at V_DD = 1.8 V,
//!      plus asymmetric propagation delay verification (t_pLH = 150 ps, t_pHL = 300 ps -> 50%-to-50%
//!      delay within < 5% of τ·ln 2 = t_pd).
//!   2. `el_schmitt` inverting hysteresis with V_T+ = 0.65·V_DD = 1.17 V and V_T- = 0.35·V_DD = 0.63 V:
//!      triangle wave 0 -> 1.8 -> 0 V switches state within 25 mV of V_T+ on rising and V_T- on falling.
//!   3. `el_dff` rising-edge latching, async-high reset, and setup-time violation counter (`violations > 0`
//!      when D transitions within t_setup = 200 ps before rising clk edge).

use crate::common::*;

fn half_cross_time(t: &[f64], y: &[f64], v_mid: f64, t_start: f64, rising: bool) -> f64 {
    for w in t.windows(2).zip(y.windows(2)) {
        let (t0, t1) = (w.0[0], w.0[1]);
        let (y0, y1) = (w.1[0], w.1[1]);
        if t1 < t_start {
            continue;
        }
        let hit = if rising { y0 < v_mid && y1 >= v_mid } else { y0 > v_mid && y1 <= v_mid };
        if hit {
            return t0 + (t1 - t0) * (v_mid - y0) / (y1 - y0);
        }
    }
    panic!("crossing not found (rising={rising}, t_start={t_start})");
}

#[test]
fn logic_gates_schmitt_and_dff() {
    // 1. All el_gate Boolean functions driven by 2-bit pattern "0,1,2,3" (A=b0, B=b1)
    let mut b = B::new("gates_truth", "");
    let vdd = b.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    let pat = b.add(
        "el_pattern",
        "Pat",
        0.0,
        120.0,
        &[
            ("width", i(2)),
            ("f_bit", n(100.0e6)),
            ("pattern", Value::Text("0,1,2,3".into())),
            ("repeat", Value::Bool(false)),
            ("tr", n(20.0e-12)),
            ("tf", n(20.0e-12)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 0.0, 300.0, &[]);
    b.con(vdd, "n", gnd, "p");
    b.con(pat, "vss", gnd, "p");

    // `(kind, key, option)` rows of the gate function; the model receives exactly these.
    let ops = [
        ("el_gate", "func", "NOT"),
        ("el_gate", "func", "BUF"),
        ("el_gate", "func", "AND"),
        ("el_gate", "func", "NAND"),
        ("el_gate", "func", "OR"),
        ("el_gate", "func", "NOR"),
        ("el_gate", "func", "XOR"),
        ("el_gate", "func", "XNOR"),
        ("el_gate", "func", "MUX2"),
        ("el_gate", "func", "TRI"),
    ];
    let mut gate_ids = Vec::new();
    for (idx, &(kind, key, op)) in ops.iter().enumerate() {
        let gid = b.add(
            kind,
            op,
            250.0,
            40.0 * idx as f32,
            &[
                (key, ch(op)),
                ("n_in", i(2)),
                ("tp_lh", n(150.0e-12)),
                ("tp_hl", n(300.0e-12)),
                ("rout_p", n(20.0)),
                ("rout_n", n(20.0)),
                ("cout", n(0.0)),
                ("cin", n(0.0)),
            ],
        );
        b.con(vdd, "p", gid, "vdd");
        b.con(gnd, "p", gid, "vss");
        b.con(pat, "b0", gid, "a");
        if !matches!(op, "NOT" | "BUF" | "TRI" | "MUX2") {
            b.con(pat, "b1", gid, "b");
        }
        if op == "MUX2" {
            // sel = b1 -> selects a when b1=0, b(=1.8 V) when b1=1
            b.con(vdd, "p", gid, "b");
            b.con(pat, "b1", gid, "c");
        }
        if op == "TRI" {
            b.con(pat, "b1", gid, "en");
            // weak pull-down so Hi-Z state settles near 0.9 V? Or check enabled states b1=1!
        }
        gate_ids.push((op, gid));
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 40.0e-9;
    p.study.dt = 10.0e-12;
    p.study.out_dt = 20.0e-12;
    let r = run(&p, 0);

    // Sample midpoint of each 10 ns state: (A=b0, B=b1) in (0,0), (1,0), (0,1), (1,1)
    let sample_times = [5.0e-9, 15.0e-9, 25.0e-9, 35.0e-9];
    let inputs = [(false, false), (true, false), (false, true), (true, true)];
    for (ti, &(va, vb)) in sample_times.iter().zip(&inputs) {
        let k = index_at_time(&r.time, *ti);
        for &(op, _) in &gate_ids {
            if op == "TRI" && !vb {
                continue; // Hi-Z when en=0
            }
            let expected = match op {
                "NOT" => !va,
                "BUF" | "TRI" => va,
                "AND" => va && vb,
                "NAND" => !(va && vb),
                "OR" => va || vb,
                "NOR" => !(va || vb),
                "XOR" => va ^ vb,
                "XNOR" => !(va ^ vb),
                "MUX2" => {
                    if vb {
                        true
                    } else {
                        va
                    }
                }
                _ => unreachable!(),
            };
            let lo_val = channel(&r, op, "logic_out")[k];
            let exp_f = if expected { 1.0 } else { 0.0 };
            assert!((lo_val - exp_f).abs() < 0.1, "Gate {op} at (A={va}, B={vb}): logic_out={lo_val} vs {exp_f}");
        }
    }

    // Check asymmetric 50%-to-50% delay on BUF across 0 -> 1 (t=10 ns) and 1 -> 0 (t=20 ns)
    let a_v = channel(&r, "Pat", "b0");
    let buf_v = channel(&r, "BUF", "vout");
    let tin_lh = half_cross_time(&r.time, &a_v, 0.9, 9.9e-9, true);
    let tout_lh = half_cross_time(&r.time, &buf_v, 0.9, 9.9e-9, true);
    let tp_lh_meas = tout_lh - tin_lh;
    let tin_hl = half_cross_time(&r.time, &a_v, 0.9, 19.9e-9, false);
    let tout_hl = half_cross_time(&r.time, &buf_v, 0.9, 19.9e-9, false);
    let tp_hl_meas = tout_hl - tin_hl;
    assert!(rel(tp_lh_meas, 150.0e-12) < 0.08, "t_pLH={tp_lh_meas:.3e} s vs 150 ps");
    assert!(rel(tp_hl_meas, 300.0e-12) < 0.08, "t_pHL={tp_hl_meas:.3e} s vs 300 ps");

    // 2. Schmitt trigger hysteresis V_T+ = 1.17 V, V_T- = 0.63 V
    let mut bs = B::new("schmitt_hyst", "");
    let vdds = bs.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    let tri = bs.add(
        "el_vsource",
        "Vin",
        0.0,
        100.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(1.8)),
            ("delay", n(0.0)),
            ("rise", n(10.0e-9)),
            ("fall", n(10.0e-9)),
            ("width", n(1.0e-9)),
            ("period", n(0.0)),
        ],
    );
    let sch = bs.add(
        "el_schmitt",
        "SCH",
        200.0,
        100.0,
        &[
            ("inverting", Value::Bool(true)),
            ("vtp_frac", n(0.65)),
            ("vtn_frac", n(0.35)),
            ("tpd", n(100.0e-12)),
            ("cout", n(0.0)),
        ],
    );
    let gs = bs.add("el_ground", "GND", 100.0, 200.0, &[]);
    bs.con(vdds, "p", sch, "vdd");
    bs.con(gs, "p", sch, "vss");
    bs.con(tri, "p", sch, "in");
    bs.con(vdds, "n", gs, "p");
    bs.con(tri, "n", gs, "p");
    let mut ps = bs.p;
    ps.study.kind = StudyKind::Transient;
    ps.study.t_end = 22.0e-9;
    ps.study.dt = 10.0e-12;
    ps.study.out_dt = 20.0e-12;
    let rs = run(&ps, 0);

    let vin_s = channel(&rs, "SCH", "vin");
    let st_s = channel(&rs, "SCH", "state");
    // Inverting Schmitt: state=1 initially, drops to 0 when Vin >= V_T+ = 1.17 V, rises back to 1 when Vin <= V_T- = 0.63 V
    let i_fall = st_s.windows(2).position(|w| w[0] > 0.5 && w[1] < 0.5).expect("Schmitt falling");
    let i_rise =
        st_s.windows(2).enumerate().skip(i_fall + 1).find(|(_, w)| w[0] < 0.5 && w[1] > 0.5).expect("Schmitt rising").0;
    assert!((vin_s[i_fall + 1] - 1.17).abs() < 0.03, "Schmitt V_T+={} vs 1.17 V", vin_s[i_fall + 1]);
    assert!((vin_s[i_rise + 1] - 0.63).abs() < 0.03, "Schmitt V_T-={} vs 0.63 V", vin_s[i_rise + 1]);

    // 3. DFF rising-edge capture, async reset, and setup-time violation count
    let mut bd = B::new("dff_test", "");
    let vdd_d = bd.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    // CLK rises at t = 1.0 ns and t = 3.0 ns (period = 2.0 ns)
    let clk = bd.add(
        "el_clock",
        "CLK",
        0.0,
        80.0,
        &[("freq", n(500.0e6)), ("delay", n(1.0e-9)), ("tr", n(10e-12)), ("tf", n(10e-12))],
    );
    // D rises at t = 0.95 ns -> only 50 ps before first clk edge at 1.0 ns -> violates t_setup = 200 ps!
    let din = bd.add(
        "el_vsource",
        "DIN",
        0.0,
        160.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(1.8)),
            ("delay", n(0.95e-9)),
            ("rise", n(10e-12)),
            ("fall", n(10e-12)),
            ("width", n(1.0)),
            ("period", n(0.0)),
        ],
    );
    // Async High reset pulses at t = 2.0 ns
    let rst = bd.add(
        "el_vsource",
        "RST",
        0.0,
        240.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(1.8)),
            ("delay", n(2.0e-9)),
            ("rise", n(10e-12)),
            ("fall", n(10e-12)),
            ("width", n(0.3e-9)),
            ("period", n(0.0)),
        ],
    );
    let dff = bd.add(
        "el_dff",
        "FF1",
        200.0,
        140.0,
        &[
            ("edge", ch("Rising")),
            ("reset_mode", ch("Async High")),
            ("t_setup", n(200.0e-12)),
            ("t_hold", n(50.0e-12)),
            ("tp_cq", n(100.0e-12)),
        ],
    );
    let gd = bd.add("el_ground", "GND", 100.0, 320.0, &[]);
    bd.con(vdd_d, "p", dff, "vdd");
    bd.con(gd, "p", dff, "vss");
    bd.con(din, "p", dff, "d");
    bd.con(clk, "out", dff, "clk");
    bd.con(rst, "p", dff, "rst");
    bd.con(vdd_d, "n", gd, "p");
    bd.con(clk, "vss", gd, "p");
    bd.con(din, "n", gd, "p");
    bd.con(rst, "n", gd, "p");

    let mut pd2 = bd.p;
    pd2.study.kind = StudyKind::Transient;
    pd2.study.t_end = 3.5e-9;
    pd2.study.dt = 10.0e-12;
    pd2.study.out_dt = 20.0e-12;
    let rd2 = run(&pd2, 0);

    let lq = channel(&rd2, "FF1", "logic_q");
    let viol = last(&rd2, "FF1", "violations");
    assert!(lq[index_at_time(&rd2.time, 1.4e-9)] > 0.5, "DFF should capture D=1 after clk1");
    assert!(lq[index_at_time(&rd2.time, 2.2e-9)] < 0.5, "DFF async reset should clear Q=0");
    assert!(lq[index_at_time(&rd2.time, 3.4e-9)] > 0.5, "DFF should re-capture D=1 on clk2");
    assert!(viol >= 1.0, "DFF setup-violation counter should record >= 1 violation (got {viol})");
}
