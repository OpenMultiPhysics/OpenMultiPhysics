//! Helmholtz resonator: a cavity of volume V behind a neck of area A and length L rings at
//! f = c/(2π)·√(A/(V·L_eff)), L_eff = L + 0.85 r (flanged inner end) + 0.61 r (unflanged outer end).

mod common;
use common::*;

#[test]
fn helmholtz_ringing_frequency() {
    let p = demo_id("gas_helmholtz");
    let r = run(&p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let c = mech.mix(&y).sound(298.15);
    let (v, l, rn) = (2e-3, 0.2, 0.01);
    let a = std::f64::consts::PI * rn * rn;
    let l_eff = l + 0.85 * rn + 0.61 * rn;
    let f_th = c / (2.0 * std::f64::consts::PI) * (a / (v * l_eff)).sqrt();
    let pc = channel(&r, "Cavity", "pressure");
    // the cavity starts 2 kPa above the ambient and must swing below it (ringing, not creeping)
    assert!(pc.iter().cloned().fold(f64::MAX, f64::min) < 101325.0 - 100.0, "no undershoot: the neck is overdamped");
    let t = period(&r.time, &pc, 0.0);
    let f = 1.0 / t;
    // the 1D neck has no end correction (L_eff = L: 49 Hz vs 47 Hz): 6 % covers both
    assert!(rel(f, f_th) < 0.06, "ringing at {f} Hz vs Helmholtz {f_th} Hz (L_eff = {l_eff} m)");
}
