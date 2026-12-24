//! Helmholtz resonator demo (`gas_helmholtz`): a cavity of volume V behind a bare 1D `gas_pipe`
//! neck of area A and length L rings at f = c/(2π)·√(A/(V·L)). Because the demo models the neck
//! with `gas_pipe` (which has no acoustic end correction, so L_eff = L = 0.2 m, f ≈ 48.8 Hz), the
//! reference frequency uses L directly; the dedicated `gas_helmholtz` component with `end_corr = true`
//! applies L_eff = L + 0.85·r + 0.61·r and is tested in `gas_helmholtz_end_correction`.

use crate::common::*;

#[test]
fn helmholtz_ringing_frequency() {
    let p = demo_id("gas_helmholtz");
    let r = run(&p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let c = mech.mix(&y).sound(298.15);
    let (v, l, rn) = (2e-3, 0.2, 0.01);
    let a = std::f64::consts::PI * rn * rn;
    let f_th = c / (2.0 * std::f64::consts::PI) * (a / (v * l)).sqrt();
    let pc = channel(&r, "Cavity", "pressure");
    // the cavity starts 2 kPa above the ambient and must swing below it (ringing, not creeping)
    assert!(pc.iter().cloned().fold(f64::MAX, f64::min) < 101325.0 - 100.0, "no undershoot: the neck is overdamped");
    let t = period(&r.time, &pc, 0.0);
    let f = 1.0 / t;
    // the bare 1D gas_pipe neck has no end correction (L_eff = L)
    assert_rel_below(f, f_th, 0.02, &format!("ringing frequency vs Helmholtz [Hz] (L = {l} m)"));
}
