//! Column separation (example hyd_column_separation): the pressure is held at the vapour pressure.
//!
//! Water at 20 C has the vapour pressure 2.339 kPa (IAPWS table). The pipe is fed from 3 bar and the valve closes in
//! 10 ms: the linear water hammer theory would give p = 3 bar - rho a v = 3 - 14.5 bar < 0, which a liquid cannot
//! take. With vapour cavities on, the lowest pressure of the pipe is the vapour pressure (not below it, within 5 %
//! above it), vapour volume forms in the pipe and at the valve node, and the cavity volume is positive but a small
//! part of the pipe volume (785 L).

use crate::common::*;

#[test]
fn column_separation_vapour_clamp() {
    let p = demo_id("hyd_column_separation");
    let r = run(&p, 0);
    let pmin = channel(&r, "Pipe", "minimum pressure").into_iter().fold(f64::INFINITY, f64::min);
    let p_vap = 2339.0;
    assert!(pmin > 0.95 * p_vap && pmin < 1.05 * p_vap, "lowest pressure {pmin} Pa vs vapour pressure {p_vap} Pa");
    let node_min = channel(&r, "Valve node", "pressure").into_iter().fold(f64::INFINITY, f64::min);
    assert!(node_min > 0.95 * p_vap, "pressure at the valve node {node_min} Pa");
    let cav_pipe = channel(&r, "Pipe", "cavity volume").into_iter().fold(0.0, f64::max);
    let cav_node = channel(&r, "Valve node", "vapour volume").into_iter().fold(0.0, f64::max);
    assert!(cav_pipe > 1e4 && cav_node > 1e4, "cavity volumes {cav_pipe} / {cav_node} mm3");
    assert!(cav_pipe < 0.1 * 785e6 && cav_node < 0.1 * 785e6, "cavities are too large: {cav_pipe} / {cav_node} mm3");
    let v0 = channel(&r, "Pipe", "velocity")[(0.05 / 1e-3) as usize];
    let a = last(&r, "Pipe", "wave speed");
    assert!(3e5 - 999.0 * a * v0 < 0.0, "the linear theory would not cavitate (rho a v = {} Pa)", 999.0 * a * v0);
}
