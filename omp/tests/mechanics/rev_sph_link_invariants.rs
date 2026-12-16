//! Revolute-spherical link (ChLinkRevoluteSpherical, example `rev_sph`): a massless rod of fixed length L = 0.6 m joins
//! the tip of a crank (revolute end, axis y) to a swinging pendulum (spherical end). Invariants of the mechanism:
//! the rod keeps its length, the revolute end keeps the rod in the plane normal to the hinge axis (the pendulum
//! stays in the plane y = 0), and with no friction the total mechanical energy (kinetic + gravitational, summed over the
//! two bodies) is conserved. Source: rigid-rod kinematics and conservation of energy for a conservative system.
//!
//! Crank: 0.4 m bar, centre at (0.2, 0, 0), tip at 0.2 m from its centre along the body x axis. Pendulum: 2 kg sphere at
//! (0.4, 0, −0.6), released at rest (E₀ = −m·g·0.6 = −11.77 J). Tolerances: rod length within 5e-4 m (position-level
//! drift of a first-order, index-3 integration; the example run gives 6e-5 m), |y| below 1e-9 m (the rod rotates only
//! about y), energy within 0.5 % of m·g·L = 11.77 J (numerical dissipation of the linearised implicit Euler step,
//! dt = 1 ms; the run gives 0.04 J).

use crate::common::*;

fn rot_x_axis(q: [f64; 4]) -> [f64; 3] {
    // first column of the rotation matrix of the unit quaternion (w, x, y, z)
    let [w, x, y, z] = q;
    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)]
}

#[test]
fn rev_sph_link_invariants() {
    let r = run(&demo_id("rev_sph"), 0);
    let g = 9.81;
    let (m_pend, len) = (2.0, 0.6);
    let c = |comp: &str, name: &str| channel(&r, comp, name);
    let (cx, cy, cz) = (c("Crank", "position x"), c("Crank", "position y"), c("Crank", "position z"));
    let (qw, qx, qy, qz) = (
        c("Crank", "quaternion w"),
        c("Crank", "quaternion x"),
        c("Crank", "quaternion y"),
        c("Crank", "quaternion z"),
    );
    let (px, py, pz) = (c("Pendulum", "position x"), c("Pendulum", "position y"), c("Pendulum", "position z"));
    let e: Vec<f64> = (0..r.time.len())
        .map(|k| {
            c("Crank", "kinetic energy")[k]
                + c("Crank", "potential energy (gravity)")[k]
                + c("Pendulum", "kinetic energy")[k]
                + c("Pendulum", "potential energy (gravity)")[k]
        })
        .collect();
    let scale = m_pend * g * len;
    let mut swing = 0.0f64;
    for k in 0..r.time.len() {
        let ax = rot_x_axis([qw[k], qx[k], qy[k], qz[k]]);
        let tip = [cx[k] + 0.2 * ax[0], cy[k] + 0.2 * ax[1], cz[k] + 0.2 * ax[2]];
        let d = ((px[k] - tip[0]).powi(2) + (py[k] - tip[1]).powi(2) + (pz[k] - tip[2]).powi(2)).sqrt();
        assert!((d - len).abs() < 5e-4, "t = {}: rod length {d} m vs {len}", r.time[k]);
        assert!(py[k].abs() < 1e-9, "t = {}: pendulum left the plane, y = {}", r.time[k], py[k]);
        assert!((e[k] - e[0]).abs() < 5e-3 * scale, "t = {}: energy {} J vs {} J", r.time[k], e[k], e[0]);
        swing = swing.max((pz[k] - pz[0]).abs());
    }
    assert!((e[0] + scale).abs() < 0.02 * scale, "initial energy {} J vs −m·g·L = {}", e[0], -scale);
    assert!(swing > 0.2, "the pendulum hardly moved: Δz = {swing} m");
}
