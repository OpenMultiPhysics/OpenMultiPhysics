//! Kinematic auto-location check for joints without explicit coordinates: in the Slider-crank
//! demo (crank length R = 0.2 m along +x from the origin), the crank-pin revolute joint must
//! resolve automatically at the crank/connecting-rod overlap `(0.2, 0.0, 0.0) m`.

use crate::common::*;

#[test]
fn joint_auto_location() {
    // the crank pin of the slider-crank demo is placed automatically at the crank/rod overlap
    let p = demo("Slider-crank");
    let b = omp::assemble::assemble(&p, 0).unwrap();
    let pin = p.components.iter().find(|c| c.name == "CrankPin").unwrap().id;
    let (_, _, pos) = b.resolved.iter().find(|r| r.0 == pin).unwrap();
    assert!((pos[0] - 0.2).abs() < 1e-9 && pos[1].abs() < 1e-9 && pos[2].abs() < 1e-9, "{pos:?}");
}
