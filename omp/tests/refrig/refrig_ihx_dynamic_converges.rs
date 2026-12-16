//! Dynamic transcritical CO2 loop with an internal heat exchanger (IHX): the Newton iteration converges to the
//! operating point of the steady solve, and the loop energy balance closes.
//!
//! Example `ref_co2_heat_pump` (case "90 bar": high-pressure control to 9 MPa, IHX effectiveness 0.5), run as a
//! transient from equalized pressures for 100 s (dt = 0.1 s). The IHX couples a cell of the high-pressure side to
//! its partner on the low-pressure side; a Jacobian without that coupling converges slowly or not at all.
//! * the run completes (no error), the gas cooler pressure reaches the 9 MPa set point within 2 % (the PI valve has
//!   a 60 s integral time);
//! * at the end the cycle is quasi-steady: the heat rejected minus the evaporator duty equals the compressor shaft
//!   power not lost through the shell, ṁ·(h_out − h_in) = (1 − f_loss)·P_shaft (f_loss = 0.1), to 3 % (the
//!   remaining storage term of the slowly settling valve loop);
//! * the capacity agrees with the steady (Static) solve of the same model to 3 %, and the IHX exchanges heat
//!   (positive, settled to 1 % over the last output interval).

use crate::common::*;

#[test]
fn co2_loop_with_ihx_settles_on_the_steady_point() {
    let case = 2; // 90 bar
    let mut ps = demo_id("ref_co2_heat_pump");
    crate::set_comp_fluid(&mut ps, "R-744 (Span-Wagner EOS)");
    let steady = run(&ps, case);
    let mut p = demo_id("ref_co2_heat_pump");
    crate::set_comp_fluid(&mut p, "R-744 (Span-Wagner EOS)");
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 100.0;
    p.study.dt = 0.1;
    p.study.out_dt = 1.0;
    let r = run(&p, case);
    let p_high = last(&r, "Compressor", "discharge pressure");
    assert!((p_high - 9.0e6).abs() < 0.02 * 9.0e6, "gas cooler pressure {p_high} Pa vs set point 9 MPa");
    let (qc, qh, pw) = (
        last(&r, "Compressor", "cooling capacity"),
        last(&r, "Compressor", "heating capacity"),
        last(&r, "Compressor", "shaft power"),
    );
    let balance = qh - qc;
    assert!(
        (balance - 0.9 * pw).abs() < 0.03 * 0.9 * pw,
        "heating − cooling = {balance} W vs (1 − f_loss)·P_shaft = {} W",
        0.9 * pw
    );
    let qs = last(&steady, "Compressor", "cooling capacity");
    assert!(rel(qc, qs) < 0.03, "cooling capacity {qc} W vs steady solve {qs} W");
    let ihx = channel(&r, "InternalHX", "heat flow");
    let (a, b) = (ihx[ihx.len() - 2], ihx[ihx.len() - 1]);
    assert!(b > 100.0 && rel(b, a) < 0.01, "IHX heat flow {a} -> {b} W");
}
