//! validation refuses bad connections.

mod common;
use common::*;

#[test]
fn validation_refuses_bad_connections() {
    use omp::model::InterfaceRef;
    let mut p = Project::default();
    let body = p.add("body", [0.0, 0.0]);
    let t = p.add("temperature_bc", [100.0, 0.0]);
    let pr = p.add("pressure", [200.0, 0.0]);
    let sh = p.add("shaft", [300.0, 0.0]);
    let r = |c: u32, interface: &str| InterfaceRef { comp: c, interface: interface.into() };
    // thermal BC on a rigid body, pressure on a rigid body, shaft to frame
    assert!(omp::validate::check_connection(&p, &r(t, "surface"), &r(body, "frame")).is_err());
    assert!(omp::validate::check_connection(&p, &r(pr, "surface"), &r(body, "frame")).is_err());
    assert!(omp::validate::check_connection(&p, &r(sh, "shaft"), &r(body, "frame")).is_err());
    let f = p.add("fixed_support", [400.0, 0.0]);
    assert!(omp::validate::check_connection(&p, &r(f, "to"), &r(body, "frame")).is_ok());
    // unconnected boundary condition is an error before running
    assert!(omp::validate::validate(&p).iter().any(|i| i.error && i.comp == Some(t)));
}
