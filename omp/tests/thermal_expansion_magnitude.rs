//! thermal expansion magnitude.

mod common;
use common::*;

#[test]
fn thermal_expansion_magnitude() {
    let r = run(&demo("Thermo-elastic bar"), 0);
    let tmean = *channel(&r, "Bar", "part temperature mean").last().unwrap();
    let ux = *channel(&r, "Bar", "face x1 mean displacement x").last().unwrap();
    let est = 1.2e-5 * (tmean - 293.0) * 0.2;
    assert!(ux > 0.0 && (ux - est).abs() / est < 0.25, "{ux} vs {est}");
}
