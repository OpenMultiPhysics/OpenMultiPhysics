//! DC operating point: Wheatstone bridge voltage 10·(1.1/2.1 − 1/2) and a Shockley diode branch
//! (470 Ω, I_s = 1 pA, n = 1) solved by Newton: I = (10 − V_d)/470 with V_d = V_T·ln(1 + I/I_s).

use crate::common::*;

#[test]
fn bridge_and_diode_operating_point() {
    let p = demo_id("el_bridge_dc");
    let r = run(&p, 0);
    assert!(r.error.is_none(), "{:?}", r.error);
    let vb = last(&r, "Bridge", "voltage");
    assert_rel_below(vb, 10.0 * (1.1 / 2.1 - 0.5), 1e-6, "bridge voltage");
    let (vd, id) = (last(&r, "Vdiode", "voltage"), last(&r, "Rd", "current"));
    assert_rel_below(id, (10.0 - vd) / 470.0, 1e-6, &format!("KVL in the diode branch (V_d = {vd} V)"));
    // thermal voltage of the circuit engine (25 °C)
    let vt = omp::circuit::semi::thermal_voltage(25.0);
    let vd_exact = vt * (1.0 + id / 1e-12).ln();
    assert!((vd - vd_exact).abs() < 1e-4, "diode law: {vd} vs {vd_exact}");
}
