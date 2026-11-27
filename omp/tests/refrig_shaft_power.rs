//! Electrically driven A/C compressor on a Chrono shaft (DC motor → shaft → R-134a cycle): the load torque the
//! compressor puts on the shaft times the shaft speed is its shaft power ṁ·(h2s − h1)/η_is, and at a steady speed
//! the motor's electromagnetic power k·i·ω supplies it.

mod common;
use common::*;

#[test]
fn compressor_torque_times_speed_is_its_shaft_power() {
    if !omp::gas::cantera::available() {
        return;
    }
    let mut p = demo_id("ref_ecompressor_ac");
    p.study.t_end = 60.0;
    let r = run(&p, 0);
    let (pw, tq, rpm) = (channel(&r, "Compressor", "shaft power"), channel(&r, "Compressor", "torque"), channel(&r, "Compressor", "speed"));
    let mut n = 0;
    for k in 0..r.time.len() {
        if r.time[k] < 20.0 || pw[k] < 100.0 {
            continue;
        }
        let w = rpm[k] * std::f64::consts::PI / 30.0;
        assert!(rel(tq[k] * w, pw[k]) < 0.01, "t = {}: torque·ω {} W vs shaft power {} W", r.time[k], tq[k] * w, pw[k]);
        n += 1;
    }
    assert!(n > 10, "the compressor does not run");
    // steady speed at the end: electromagnetic power of the DC motor (k = 0.115 N·m/A) = compressor shaft power
    let i = last(&r, "MotorCurrent", "current");
    let w = last(&r, "CompressorShaft", "speed");
    let pm = 0.115 * i * w;
    assert!(rel(pm, *pw.last().unwrap()) < 0.03, "motor k·i·ω {pm} W vs compressor {} W", pw.last().unwrap());
    // the cycle closes: condenser heat = evaporator heat + shaft power (no shell loss)
    let (qc, qh) = (last(&r, "Compressor", "cooling capacity"), last(&r, "Compressor", "heating capacity"));
    assert!(qh > qc && qh < qc + 1.5 * pw.last().unwrap(), "Q_cond {qh} W, Q_evap {qc} W");
}
