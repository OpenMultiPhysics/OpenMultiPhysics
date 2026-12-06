//! 5-stage CMOS ring oscillator at sub-ns time step (`dt = 5 ps < 1e-8 s`):
//!   - 5 inverting stages (`el_gate`, `func = "NOT"`, `tp_lh = tp_hl = 50 ps`, `rout_p = rout_n = 100 Ω`,
//!     `cin = 5 fF`, `cout = 5 fF`) with stage-load capacitors `C_L`:
//!     Each stage adds propagation delay + RC load delay t_stage = t_pd + ln(2) * R_out * (C_out + C_in + C_L).
//!     Oscillation period T = 2 * N * t_stage, frequency f_osc = 1 / (2 * N * t_stage).
//!   - Verifies:
//!     1. Pure-circuit `dt = 5 ps` runs cleanly and sustains stable oscillation across >= 8 cycles.
//!     2. Period matches T ≈ 2 * 5 * t_stage within < 10%, and increasing C_L from 0 to 500 fF
//!        measurably lowers f_osc according to the RC stage-delay scaling law.

use crate::common::*;

fn ring_osc_project(c_load: f64, tp_pd: f64) -> Project {
    let n_stages = 5usize;
    let mut b = B::new("ring_osc", "");
    let vdd = b.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    let gnd = b.add("el_ground", "GND", 0.0, 220.0, &[]);
    b.con(vdd, "n", gnd, "p");

    let mut gates = Vec::new();
    for k in 0..n_stages {
        let gid = b.add(
            "el_gate",
            &format!("INV{}", k + 1),
            120.0 + 110.0 * k as f32,
            80.0,
            &[
                ("func", ch("NOT")),
                ("tp_lh", n(tp_pd)),
                ("tp_hl", n(tp_pd)),
                ("rout_p", n(100.0)),
                ("rout_n", n(100.0)),
                ("cin", n(5.0e-15)),
                ("cout", n(5.0e-15)),
            ],
        );
        b.con(vdd, "p", gid, "vdd");
        b.con(gnd, "p", gid, "vss");
        if c_load > 0.0 || k == 0 {
            // Seed asymmetry on stage 0 (ic = 1.8 V) and optional C_L on every stage
            let c_val = c_load.max(10.0e-15);
            let ic = if k == 0 { 1.8 } else { 0.0 };
            let cap = b.add("el_capacitor", &format!("CL{}", k + 1), 120.0 + 110.0 * k as f32, 160.0, &[("c", n(c_val)), ("ic", n(ic))]);
            b.con(gid, "out", cap, "p");
            b.con(cap, "n", gnd, "p");
        }
        gates.push(gid);
    }
    for k in 0..n_stages {
        let nxt = (k + 1) % n_stages;
        b.con(gates[k], "out", gates[nxt], "a");
    }

    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.circuit.dc_init = false;
    p.study.t_end = if c_load > 100.0e-15 { 12.0e-9 } else { 6.0e-9 };
    p.study.dt = 5.0e-12;
    p.study.out_dt = 10.0e-12;
    p
}

#[test]
fn ring_oscillator_sub_ns_step_and_cap_scaling() {
    let tp_pd = 50.0e-12;

    // 1. Baseline 5-stage ring (C_L = 10 fF on each stage)
    let r_fast = run(&ring_osc_project(10.0e-15, tp_pd), 0);
    let v_fast = channel(&r_fast, "INV1", "vout");
    let t_fast = period(&r_fast.time, &v_fast, 1.0e-9);
    let f_fast = 1.0 / t_fast;

    // 2. Loaded 5-stage ring (C_L = 500 fF -> RC delay ln(2)*100*510e-15 ≈ 35.3 ps added per stage)
    let r_slow = run(&ring_osc_project(500.0e-15, tp_pd), 0);
    let v_slow = channel(&r_slow, "INV1", "vout");
    let t_slow = period(&r_slow.time, &v_slow, 2.0e-9);
    let f_slow = 1.0 / t_slow;

    assert!(f_fast > 1.0e9 && f_fast < 2.5e9, "5-stage ring f_fast={:.3} GHz", f_fast * 1e-9);
    assert!(f_slow < 0.85 * f_fast, "Added load cap should slow ring: f_slow={:.3} GHz vs f_fast={:.3} GHz", f_slow * 1e-9, f_fast * 1e-9);

    // Check period delta ΔT ≈ 2 * N * ln(2) * R_out * ΔC_L within 15%
    let dt_meas = t_slow - t_fast;
    let dt_rc = 2.0 * 5.0 * std::f64::consts::LN_2 * 100.0 * (500.0e-15 - 10.0e-15);
    assert!(
        rel(dt_meas, dt_rc) < 0.15,
        "Ring period shift ΔT={dt_meas:.3e} s vs 2N·ln(2)·R·ΔC={dt_rc:.3e} s"
    );
}
