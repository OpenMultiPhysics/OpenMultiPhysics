//! Turbojet spool at its steady speed (starter off): the shaft torque balance J·dω/dt = (P_turbine − P_compressor)/ω
//! makes the turbine power equal the compressor power, and the turbine's enthalpy drop feeds exactly that power.

mod common;
use common::*;

#[test]
fn steady_spool_balances_turbine_and_compressor_power() {
    let r = run(&demo_id("gas_turbojet"), 0);
    let (pt, pc) = (last(&r, "Turbine", "power"), last(&r, "Compressor", "power"));
    assert!(pc > 1e4, "compressor power {pc} W");
    // residual acceleration of the spool (J = 1.5e-4 kg·m²) over the last samples
    let w = channel(&r, "Spool", "speed");
    let n = w.len();
    let dwdt = (w[n - 1] - w[n - 11]) / (r.time[n - 1] - r.time[n - 11]);
    let p_acc = 1.5e-4 * dwdt * w[n - 1];
    // the reported powers are the values of the last rate evaluation of the step (the shaft sees step means)
    assert!((pt - pc - p_acc).abs() < 0.03 * pt, "turbine {pt} W vs compressor {pc} W + spool {p_acc} W");
    assert!(rel(pt, pc) < 0.03, "turbine {pt} W vs compressor {pc} W");
}
