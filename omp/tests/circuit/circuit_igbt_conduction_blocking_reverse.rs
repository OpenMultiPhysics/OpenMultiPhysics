//! IGBT with free-wheeling diode (`el_igbt`, Custom data: V_ce0 = 0.9 V, r_ce = 20 mΩ, V_th = 5.5 V, diode V_f = 0.9 V,
//! r_d = 20 mΩ, no junction temperature model, tc_vce = 0). Source: the piecewise-linear device model of the component
//! help (on-state v = V_ce0 + r_ce·i, off-state leak g_off = 1 nS in the channel and in the diode, diode v = −(V_f + r_d·i_d)).
//! * Q1, gate 15 V, 20 A forced from a current source: V_ce = 0.9 + 0.02·20 = 1.3 V, conduction loss 1.3 V·20 A = 26 W.
//! * Q2, same, 40 A: V_ce = 1.7 V (linear in the current, slope r_ce), loss 68 W.
//! * Q3, gate 0 V, −10 A (the current returns from the emitter to the collector through the diode): V_ds = −(0.9 + 0.02·10)
//!   = −1.1 V, channel current −10 A, conduction loss 1.1 V·10 A = 11 W.
//! * Q4, gate 5.0 V (below V_th) blocks 100 V behind 1 kΩ: V_ce = 100 V·(1 − 1 kΩ·2 nS) = 99.98 V, leakage 0.2 µA; Q5 with
//!   gate 6.0 V (above V_th) at the same load saturates: V_ce = 0.9 + 0.02·I with I = (100 − V_ce)/1 kΩ.
//! Tolerance: 1e-3 relative on the on-state values (the piecewise-linear branch is solved exactly; the margin covers the
//! 1 nS leak of the off branches and the solver tolerance), 1e-4 relative on the blocking voltage (the 2 nS leak itself is 2e-5).

use crate::common::*;

fn igbt(m: &mut B, name: &str, y: f32) -> u32 {
    m.add(
        "el_igbt",
        name,
        150.0,
        y,
        &[
            ("preset", ch("Custom")),
            ("vth", n(5.5)),
            ("vce0", n(0.9)),
            ("rce", n(0.02)),
            ("tc_vce", n(0.0)),
            ("vf", n(0.9)),
            ("rd", n(0.02)),
            ("thermal", b(false)),
        ],
    )
}

#[test]
fn igbt_conduction_reverse_diode_and_blocking() {
    let mut m = B::new("IGBT states", "");
    let g = m.add("el_ground", "GND", 150.0, 900.0, &[]);
    // forced-current branches: source p -> collector, emitter -> ground; gate from a DC source
    let cases = [("Q1", 20.0, 15.0), ("Q2", 40.0, 15.0), ("Q3", -10.0, 0.0)];
    for (k, (name, i_dc, vg_dc)) in cases.iter().enumerate() {
        let y = 150.0 * k as f32;
        let q = igbt(&mut m, name, y);
        let is = m.add("el_isource", &format!("I{name}"), 0.0, y, &[("dc", n(*i_dc))]);
        let vg = m.add("el_vsource", &format!("Vg{name}"), 300.0, y, &[("dc", n(*vg_dc))]);
        m.con(is, "p", q, "c");
        m.con(is, "n", g, "p");
        m.con(q, "e", g, "p");
        m.con(vg, "p", q, "g");
        m.con(vg, "n", g, "p");
    }
    // blocking and just-above-threshold branches: 100 V behind 1 kΩ
    for (k, (name, vg_dc)) in [("Q4", 5.0), ("Q5", 6.0)].iter().enumerate() {
        let y = 600.0 + 150.0 * k as f32;
        let q = igbt(&mut m, name, y);
        let vdc = m.add("el_vsource", &format!("Vdc{name}"), 0.0, y, &[("dc", n(100.0))]);
        let rs = m.add("el_resistor", &format!("R{name}"), 75.0, y, &[("r", n(1000.0))]);
        let vg = m.add("el_vsource", &format!("Vg{name}"), 300.0, y, &[("dc", n(*vg_dc))]);
        m.con(vdc, "p", rs, "p");
        m.con(rs, "n", q, "c");
        m.con(vdc, "n", g, "p");
        m.con(q, "e", g, "p");
        m.con(vg, "p", q, "g");
        m.con(vg, "n", g, "p");
    }
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1e-4;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-5;
    let r = run(&p, 0);

    // forward conduction: V_ce0 + r_ce·I and the conduction loss V·I
    for (name, i, v, loss) in [("Q1", 20.0, 1.3, 26.0), ("Q2", 40.0, 1.7, 68.0)] {
        let (vm, im, pm) =
            (last(&r, name, "voltage Vds"), last(&r, name, "current"), last(&r, name, "conduction loss"));
        assert!(rel(vm, v) < 1e-3, "{name}: V_ce {vm} V vs {v} V");
        assert!(rel(im, i) < 1e-3, "{name}: current {im} A vs {i} A");
        assert!(rel(pm, loss) < 1e-3, "{name}: conduction loss {pm} W vs {loss} W");
    }
    // reverse current through the free-wheeling diode with the gate off
    let (vm, im, pm) = (last(&r, "Q3", "voltage Vds"), last(&r, "Q3", "current"), last(&r, "Q3", "conduction loss"));
    assert!(rel(vm, -1.1) < 1e-3, "Q3: V_ds {vm} V vs −1.1 V");
    assert!(rel(im, -10.0) < 1e-3, "Q3: current {im} A vs −10 A");
    assert!(rel(pm, 11.0) < 1e-3, "Q3: diode loss {pm} W vs 11 W");
    // gate below the threshold blocks, above it saturates
    let (v4, i4) = (last(&r, "Q4", "voltage Vds"), last(&r, "Q4", "current"));
    assert!(rel(v4, 100.0) < 1e-4, "Q4 (gate 5.0 V): blocking voltage {v4} V vs 100 V");
    assert!(i4.abs() < 1e-6, "Q4 (gate 5.0 V): leakage {i4} A");
    // Q5: I = (100 − V)/1k, V = 0.9 + 0.02·I  =>  I = 99.1/(1000 + 0.02)
    let i5_ref = 99.1 / 1000.02;
    let (v5, i5) = (last(&r, "Q5", "voltage Vds"), last(&r, "Q5", "current"));
    assert!(rel(i5, i5_ref) < 1e-3, "Q5 (gate 6.0 V): current {i5} A vs {i5_ref} A");
    assert!(rel(v5, 0.9 + 0.02 * i5_ref) < 1e-3, "Q5 (gate 6.0 V): V_ce {v5} V vs {} V", 0.9 + 0.02 * i5_ref);
}
