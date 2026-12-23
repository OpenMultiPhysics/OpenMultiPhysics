//! MOSFET on-state: a 10 A DC current through a gate-driven MOSFET (R_ds,on = 50 mΩ) dissipates I²·R_ds,on,
//! the voltage drop is I·R_ds,on; the same current through an ideal-diode-like piecewise-linear diode gives V_f + r_d·I.

use crate::common::*;

#[test]
fn mosfet_conduction_loss() {
    let mut m = B::new("MOSFET conduction", "");
    let i = m.add("el_isource", "I1", 0.0, 0.0, &[("dc", n(10.0))]);
    let q = m.add(
        "el_mosfet",
        "Q1",
        150.0,
        0.0,
        &[("preset", ch("Custom")), ("rds_on", n(0.05)), ("thermal", b(false)), ("vf", n(0.9)), ("rd", n(0.02))],
    );
    let vg = m.add("el_vsource", "Vg", 150.0, 150.0, &[("dc", n(10.0))]);
    let d = m.add(
        "el_diode",
        "D1",
        300.0,
        0.0,
        &[("preset", ch("Custom")), ("vf", n(0.8)), ("rd", n(0.01)), ("thermal", b(false))],
    );
    let g = m.add("el_ground", "GND", 150.0, 300.0, &[]);
    // source current flows out of p: through the MOSFET (d → s) to ground; a second source through the diode
    let i2 = m.add("el_isource", "I2", 300.0, 150.0, &[("dc", n(10.0))]);
    m.con(i, "p", q, "d");
    m.con(i, "n", g, "p");
    m.con(q, "s", g, "p");
    m.con(vg, "p", q, "g");
    m.con(vg, "n", g, "p");
    m.con(i2, "p", d, "p");
    m.con(i2, "n", g, "p");
    m.con(d, "n", g, "p");
    let mut p = m.p;
    p.study.t_end = 1e-4;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-5;
    let r = run(&p, 0);
    assert_rel_below(last(&r, "Q1", "voltage Vds"), 0.5, 1e-3, "MOSFET Vds");
    assert_rel_below(last(&r, "Q1", "conduction loss"), 5.0, 1e-3, "MOSFET conduction loss");
    assert_rel_below(last(&r, "D1", "voltage"), 0.8 + 0.01 * 10.0, 1e-3, "diode forward voltage");
    assert_rel_below(last(&r, "D1", "current"), 10.0, 1e-3, "diode current");
}
