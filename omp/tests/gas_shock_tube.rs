//! Sod shock tube (γ = 1.4; 1 bar, ρ = 1 | 0.1 bar, ρ = 0.125): exact star-region pressure
//! p* = 30313 Pa and contact (particle) velocity u* = 293 m/s.

mod common;
use common::*;

#[test]
fn shock_tube_plateau_pressure_and_contact_velocity() {
    let p = demo_id("gas_shock_tube");
    let r = run(&p, 0);
    // probes at 0.1 and 0.2 m of the driven pipe lie between the contact and the shock at t_end
    for x in ["0.1", "0.2"] {
        let ps = last(&r, "Driven", &format!("pressure @ {x} m"));
        assert!(rel(ps, 30313.0) < 0.01, "p* at {x} m = {ps} Pa vs 30313 Pa");
    }
    // velocity of the gas at the diaphragm (after the expansion fan has passed)
    let u = last(&r, "Driven", "velocity a");
    assert!(rel(u, 293.0) < 0.02, "contact velocity {u} m/s vs 293 m/s");
    let u2 = last(&r, "Driver", "velocity b");
    assert!(rel(u2, 293.0) < 0.02, "velocity at driver end {u2} m/s");
    // the undisturbed driven gas ahead of the shock keeps its pressure (shock at x ≈ 0.33 m: 554 m/s × 0.6 ms)
    assert!(rel(last(&r, "Driven", "pressure b"), 1e4) < 1e-6);
}
