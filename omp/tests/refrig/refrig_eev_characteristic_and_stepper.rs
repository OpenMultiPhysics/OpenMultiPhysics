//! Electronic expansion valve: flow characteristic and stepper.
//!
//! * linear characteristic: area fraction f(x) = x; modified equal percentage f(x) = (R^x − 1)/(R − 1), R = 30:
//!   f(0) = 0, f(1) = 1, f(0.5) = (√30 − 1)/29 = 0.15437, and `stroke` is the inverse (round trip to 1e-12);
//! * orifice flow ṁ = C_d·A_max·f(x)·√(2ρΔp): for C_d·A_max = 0.3 mm², x = 0.5 (linear), ρ = 1150 kg/m³ and
//!   Δp = 6 bar the flow is 0.15e-6·√(2·1150·6e5) = 5.57 g/s, and it doubles with a doubled stroke;
//! * the stepper moves at most rate/steps·h per time step (50 steps/s of 500 steps: 0.1 per second) and the position is held
//!   on whole steps (round to 1/500);
//! * `position_for` refuses a flow area above C_d·A_max.

use omp::model::FnSpec;
use omp::refrig::eev::{Charact, Eev};

fn valve(charact: Charact) -> Eev {
    Eev { cda_max: 0.3e-6, steps: 500.0, rate: 50.0, charact, pos_min: 0.02, sh_set: FnSpec::Const { v: 5.0 } }
}

#[test]
fn characteristic_orifice_flow_and_stepper_limits() {
    let lin = valve(Charact::Linear);
    let ep = valve(Charact::EqualPct(30.0));
    for x in [0.0, 0.1, 0.5, 0.9, 1.0] {
        assert!((lin.frac(x) - x).abs() < 1e-15, "linear f({x})");
        assert!((ep.stroke(ep.frac(x)) - x).abs() < 1e-12, "equal percentage round trip at {x}");
    }
    assert!(ep.frac(0.0).abs() < 1e-15 && (ep.frac(1.0) - 1.0).abs() < 1e-15);
    assert!((ep.frac(0.5) - (30.0_f64.sqrt() - 1.0) / 29.0).abs() < 1e-12, "f(0.5) = {}", ep.frac(0.5));
    // the flow
    let (rho, dp): (f64, f64) = (1150.0, 6e5);
    let mdot = |x: f64| lin.area(x) * (2.0 * rho * dp).sqrt();
    assert!((mdot(0.5) - 5.57e-3).abs() < 1e-5, "ṁ(0.5) = {} kg/s", mdot(0.5));
    assert!((mdot(0.5) / mdot(0.25) - 2.0).abs() < 1e-12);
    // stepper
    assert!((lin.advance(0.2, 1.0, 1.0) - 0.3).abs() < 1e-12, "10 % of the stroke per second");
    assert!((lin.advance(0.2, 0.0, 0.5) - 0.15).abs() < 1e-12, "and downward");
    assert!((lin.advance(0.2, 0.22, 1.0) - 0.22).abs() < 1e-12, "no overshoot of the command");
    assert!(
        (lin.quantize(0.2013) - 0.202).abs() < 1e-12 && (lin.quantize(0.2009) - 0.2).abs() < 1e-12,
        "whole steps of 1/500"
    );
    // capacity
    assert!((lin.position_for(0.15e-6).unwrap() - 0.5).abs() < 1e-12);
    assert!(lin.position_for(0.31e-6).is_none());
}
