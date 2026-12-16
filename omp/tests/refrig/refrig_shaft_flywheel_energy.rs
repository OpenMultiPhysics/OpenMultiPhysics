//! Compressor on a free Chrono shaft: the kinetic energy the flywheel loses is the work the compressor takes from it.
//!
//! A shaft of inertia J = 0.05 kg·m² spinning at 3000 rpm drives an R-134a quasi-steady cycle (10 cm³, η_is = 0.7,
//! f_loss = 0.1; condenser air 308.15 K, evaporator air 300 K) through the compressor's 'shaft' interface and nothing
//! else. The compressor loads the shaft with the torque P_shaft/ω (P_shaft = ṁ·(h2s − h1)/η_is, including the part lost
//! through the shell), so by the power balance of a rigid rotor, d/dt(½·J·ω²) = −T·ω = −P_shaft:
//! * ½·J·(ω0² − ω(t)²) = ∫ P_shaft dt at every sample (a run of the model: 2467 J of kinetic energy at the start, the
//!   speed falls to 1184 rpm in 10 s, P_shaft from 328 to 103 W);
//! * the compressor's speed channel follows the shaft (the loop is stepped with the speed of the shaft at the start of
//!   a step, so the channel lags the shaft by one 10 ms step: 0.2 % of the speed at most);
//! * the torque channel times the shaft speed is the shaft power.
//! Tolerances: the energy balance within 1 % of the energy lost (explicit coupling of the torque over a 10 ms step,
//! a lag of about dt/τ = 2·10⁻⁴ of the power, and the trapezoid rule over the 50 ms output samples); speed 0.5 %.
//! The speed stays above 300 rpm, where the compressor pumps at its full cycle flow.

use crate::common::*;

const J: f64 = 0.05;

#[test]
fn flywheel_energy_loss_is_the_compressor_shaft_work() {
    let w0 = 3000.0 * std::f64::consts::PI / 30.0;
    let mut b = B::new("flywheel on a compressor", "");
    let fw = b.add("shaft", "Flywheel", 0.0, 400.0, &[("inertia", n(J)), ("speed0", n(w0))]);
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch("R-134a (Tillner-Roth EOS)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(10.0)),
            ("eta_is", n(0.7)),
            ("f_loss", n(0.1)),
            ("drive", ch("Shaft (shaft interface)")),
            ("rpm_static", n(3000.0)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        200.0,
        0.0,
        &[("ua", n(120.0)), ("flow", n(0.25)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 308.15 }))],
    );
    let valve = b.add(
        "ref_valve",
        "Valve",
        400.0,
        0.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        200.0,
        200.0,
        &[("ua", n(150.0)), ("flow", n(0.15)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.con(comp, "shaft", fw, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 10.0;
    s.dt = 0.01;
    s.out_dt = 0.05;
    let r = run(&b.p, 0);
    let w = channel(&r, "Flywheel", "speed");
    let pw = channel(&r, "Compressor", "shaft power");
    let tq = channel(&r, "Compressor", "torque");
    let rpm = channel(&r, "Compressor", "speed");
    assert!(rel(w[0], w0) < 1e-6, "initial speed {} rad/s", w[0]);
    assert!(w[w.len() - 1] < 0.6 * w0 && rpm[rpm.len() - 1] > 300.0, "the flywheel slows to {} rad/s", w[w.len() - 1]);
    let mut work = 0.0;
    let lost_end = 0.5 * J * (w0 * w0 - w[w.len() - 1].powi(2));
    for k in 1..w.len() {
        work += 0.5 * (pw[k - 1] + pw[k]) * (r.time[k] - r.time[k - 1]);
        let lost = 0.5 * J * (w0 * w0 - w[k] * w[k]);
        assert!(
            (lost - work).abs() < 0.01 * lost_end,
            "t = {}: kinetic energy lost {lost} J vs ∫P dt {work} J",
            r.time[k]
        );
        assert!(
            rel(rpm[k], w[k] * 30.0 / std::f64::consts::PI) < 0.005,
            "t = {}: compressor speed {} rpm vs shaft {} rpm",
            r.time[k],
            rpm[k],
            w[k] * 30.0 / std::f64::consts::PI
        );
        assert!(
            rel(tq[k] * rpm[k] * std::f64::consts::PI / 30.0, pw[k]) < 1e-3,
            "t = {}: torque·ω vs shaft power {}",
            r.time[k],
            pw[k]
        );
    }
    assert!(lost_end > 1000.0, "energy lost {lost_end} J");
}
