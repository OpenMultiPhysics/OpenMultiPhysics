#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Mixed-signal half-bridge gate driver: Schmitt trigger + dead-time interlock + BJT totem-pole + power buck stage.
///
/// A 50 kHz, 0–10 V PWM source (`D = 0.4`) is conditioned by `el_schmitt` (`V_T+ = 6.5 V`,
/// `V_T- = 3.5 V`), split into complementary high/low commands with asymmetric RC turn-on delay
/// (`200 Ω * 1.5 nF`, fast Schottky turn-off) and `el_gate` (`NOT`, `AND`) interlock enforcing
/// `t_dead ~ 340 ns` shoot-through protection. The low-side gate uses a complementary `el_npn` /
/// `el_pnp` emitter-follower totem-pole driver (`Rg = 5 Ω`), while the high-side uses a bootstrap
/// level-shifted follower (`el_vcvs`) driving a 48 V -> 19.2 V synchronous buck `el_mosfet` half-bridge
/// (`L = 100 uH`, `C = 47 uF`, `R_load = 4 Ω`).
pub fn build() -> Project {
    let mut b = B::new(
        "Mixed-signal gate driver - Schmitt, dead-time logic and BJT totem-pole",
        "Mixed-signal power gate driver and 48 V synchronous buck converter (50 kHz, D = 0.4): a PWM input passes through a Schmitt trigger (el_schmitt) into an asymmetric RC + Schottky + AND/NOT dead-time interlock (el_gate) enforcing t_dead ≈ 340 ns to prevent half-bridge shoot-through. A complementary NPN/PNP totem-pole stage (el_npn + el_pnp) drives the low-side 100 V power MOSFET gate, while a bootstrap-referenced level-shifter drives the high-side MOSFET. Analytic check: V_out ≈ D·V_bus = 0.4 × 48 V = 19.2 V minus conduction/dead-time drops, and gate waveforms show clean ~340 ns non-overlap.",
    );

    let vpwm = b.add(
        "el_pwm",
        "PWM_in",
        60.0,
        160.0,
        &[("lo", n(0.0)), ("hi", n(10.0)), ("fsw", n(50e3)), ("duty", f(FnSpec::Const { v: 0.4 }))],
    );
    let vdrv = b.add("el_vsource", "Vdrv", 60.0, 40.0, &[("wave", ch("DC")), ("dc", n(10.0))]);
    let gnd1 = b.add("el_ground", "GND1", 60.0, 440.0, &[]);

    let schmitt = b.add(
        "el_schmitt",
        "Schmitt",
        200.0,
        160.0,
        &[
            ("inverting", no()),
            ("vtp_frac", n(0.65)),
            ("vtn_frac", n(0.35)),
            ("tpd", n(5e-9)),
        ],
    );
    let inv_l = b.add("el_gate", "InvL", 340.0, 340.0, &[("func", ch("NOT")), ("tp_lh", n(10e-9)), ("tp_hl", n(10e-9))]);

    // Asymmetric RC + Schottky turn-on delay networks
    let rdh = b.add("el_resistor", "Rdh", 340.0, 220.0, &[("r", n(200.0))]);
    let ddh = b.add("el_diode", "Ddh", 340.0, 120.0, &[("preset", ch("Generic 40 V / 10 A Schottky"))]);
    let cdh = b.add("el_capacitor", "Cdh", 480.0, 240.0, &[("c", n(1.5e-9))]);

    let rdl = b.add("el_resistor", "Rdl", 480.0, 420.0, &[("r", n(200.0))]);
    let ddl = b.add("el_diode", "Ddl", 480.0, 520.0, &[("preset", ch("Generic 40 V / 10 A Schottky"))]);
    let cdl = b.add("el_capacitor", "Cdl", 620.0, 460.0, &[("c", n(1.5e-9))]);

    let and_h = b.add("el_gate", "AND_H", 620.0, 140.0, &[("func", ch("AND")), ("n_in", i(2)), ("tp_lh", n(10e-9)), ("tp_hl", n(10e-9))]);
    let and_l = b.add("el_gate", "AND_L", 620.0, 340.0, &[("func", ch("AND")), ("n_in", i(2)), ("tp_lh", n(10e-9)), ("tp_hl", n(10e-9))]);
    let gnd2 = b.add("el_ground", "GND2", 480.0, 620.0, &[]);

    // High-side level-shifted gate drive + Low-side NPN/PNP totem pole
    let e_hs = b.add("el_vcvs", "HS_Drv", 780.0, 140.0, &[("mu", n(1.0))]);
    let rgh = b.add("el_resistor", "Rgh", 920.0, 140.0, &[("r", n(5.0))]);
    let rpdh = b.add("el_resistor", "RpdH", 920.0, 240.0, &[("r", n(1e5))]);

    let qn = b.add("el_npn", "Q_NPN", 780.0, 300.0, &[("preset", ch("Generic Fast-Switch NPN"))]);
    let qp = b.add("el_pnp", "Q_PNP", 780.0, 440.0, &[("preset", ch("Generic Fast-Switch PNP"))]);
    let rgl = b.add("el_resistor", "Rgl", 920.0, 360.0, &[("r", n(5.0))]);
    let rpdl = b.add("el_resistor", "RpdL", 920.0, 480.0, &[("r", n(1e5))]);

    // Power 48 V half-bridge + buck LC filter
    let vbus = b.add("el_vsource", "Vbus", 1080.0, 40.0, &[("wave", ch("DC")), ("dc", n(48.0))]);
    let qh = b.add("el_mosfet", "Q_H", 1080.0, 180.0, &[("preset", ch("Generic 100 V / 40 A Si MOSFET"))]);
    let ql = b.add("el_mosfet", "Q_L", 1080.0, 380.0, &[("preset", ch("Generic 100 V / 40 A Si MOSFET"))]);
    let l_out = b.add("el_inductor", "L1", 1240.0, 280.0, &[("l", n(100e-6)), ("r", n(0.05)), ("ic", n(4.6))]);
    let c_out = b.add("el_capacitor", "C1", 1380.0, 380.0, &[("c", n(47e-6)), ("ic", n(18.5))]);
    let r_load = b.add("el_resistor", "Rload", 1520.0, 380.0, &[("r", n(4.0))]);
    let vout = b.add("el_voltmeter", "Vout", 1520.0, 240.0, &[]);
    let vsw = b.add("el_voltmeter", "Vsw", 1240.0, 160.0, &[]);
    let gnd3 = b.add("el_ground", "GND3", 1240.0, 560.0, &[]);

    // Grounds & 10 V logic supply
    b.con(vdrv, "n", gnd1, "p");
    b.con(vpwm, "n", gnd1, "p");
    for u in [schmitt, inv_l, and_h, and_l] {
        b.con(vdrv, "p", u, "vdd");
        b.con(u, "vss", gnd1, "p");
    }
    b.con(vpwm, "p", schmitt, "in");

    // High-side interlock
    b.con(schmitt, "out", and_h, "a");
    b.con(schmitt, "out", rdh, "p");
    b.con(schmitt, "out", ddh, "n");
    b.con(rdh, "n", ddh, "p");
    b.con(rdh, "n", cdh, "p");
    b.con(rdh, "n", and_h, "b");
    b.con(cdh, "n", gnd2, "p");

    // Low-side interlock
    b.con(schmitt, "out", inv_l, "a");
    b.con(inv_l, "out", and_l, "a");
    b.con(inv_l, "out", rdl, "p");
    b.con(inv_l, "out", ddl, "n");
    b.con(rdl, "n", ddl, "p");
    b.con(rdl, "n", cdl, "p");
    b.con(rdl, "n", and_l, "b");
    b.con(cdl, "n", gnd2, "p");

    // High-side driver
    b.con(and_h, "out", e_hs, "cp");
    b.con(e_hs, "cn", gnd2, "p");
    b.con(e_hs, "p", rgh, "p");
    b.con(rgh, "n", qh, "g");
    b.con(qh, "g", rpdh, "p");
    b.con(rpdh, "n", qh, "s");
    b.con(e_hs, "n", qh, "s");

    // Low-side NPN/PNP totem-pole driver
    b.con(and_l, "out", qn, "b");
    b.con(and_l, "out", qp, "b");
    b.con(qn, "c", vdrv, "p");
    b.con(qp, "c", gnd2, "p");
    b.con(qn, "e", qp, "e");
    b.con(qn, "e", rgl, "p");
    b.con(rgl, "n", ql, "g");
    b.con(ql, "g", rpdl, "p");
    b.con(rpdl, "n", gnd3, "p");

    // Power stage
    b.con(vbus, "p", qh, "d");
    b.con(vbus, "n", gnd3, "p");
    b.con(qh, "s", ql, "d");
    b.con(ql, "s", gnd3, "p");
    b.con(qh, "s", l_out, "p");
    b.con(qh, "s", vsw, "p");
    b.con(vsw, "n", gnd3, "p");
    b.con(l_out, "n", c_out, "p");
    b.con(c_out, "p", r_load, "p");
    b.con(c_out, "p", vout, "p");
    b.con(c_out, "n", gnd3, "p");
    b.con(r_load, "n", gnd3, "p");
    b.con(vout, "n", gnd3, "p");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2e-4;
    s.dt = 50e-9;
    s.out_dt = 50e-9;
    s.circuit.sw_points = 40.0;
    s.gravity = [0.0; 3];
    b.p
}
