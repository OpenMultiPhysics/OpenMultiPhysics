//! Torque-free symmetric rigid body (no gravity, no joints): kinetic energy is conserved and the
//! symmetry axis precesses about the constant angular momentum H at the rate |H| / I1.

use crate::common::*;

#[test]
fn torque_free_precession() {
    let (r, len, rho) = (0.1, 0.4, 1000.0);
    let pi = std::f64::consts::PI;
    let m = pi * r * r * len * rho;
    let (i1, i3) = (m * (3.0 * r * r + len * len) / 12.0, 0.5 * m * r * r);
    let (w1, w3) = (2.0, 10.0);
    let mut bld = B::new("free body", "");
    let rotor = bld.add("body", "Rotor", 0.0, 0.0, &[("density", n(rho)), ("angvel", v3(w1, 0.0, w3))]);
    bld.set_geom(rotor, cyl_asset("Rotor", [0.0, 0.0, -0.5 * len], [0.0, 0.0, 0.5 * len], r));
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 3.0;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-2;
    p.study.integrator = Integrator::Hht;
    let res = run(&p, 0);
    let ke = channel(&res, "Rotor", "kinetic energy");
    let ke0 = 0.5 * (i1 * w1 * w1 + i3 * w3 * w3);
    let drift = ke.iter().fold(0.0f64, |a, e| a.max((e - ke0).abs()));
    assert!(drift < 5e-3 * ke0, "kinetic energy drifts by {drift} J of {ke0}");
    // H (world, constant) and the symmetry axis z_b(t) from the quaternion
    let h = [i1 * w1, 0.0, i3 * w3];
    let hn = (h[0] * h[0] + h[2] * h[2]).sqrt();
    let u = [h[0] / hn, 0.0, h[2] / hn];
    let q = ["w", "x", "y", "z"].map(|c| channel(&res, "Rotor", &format!("quaternion {c}")));
    // reference basis in the plane normal to H
    let e1 = [u[2], 0.0, -u[0]];
    let e2 = [0.0, 1.0, 0.0];
    let mut phi = vec![];
    for k in 0..res.time.len() {
        let (w, x, y, z) = (q[0][k], q[1][k], q[2][k], q[3][k]);
        let zb = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)];
        let a = (zb[0] * e2[0] + zb[1] * e2[1] + zb[2] * e2[2]).atan2(zb[0] * e1[0] + zb[1] * e1[1] + zb[2] * e1[2]);
        let prev: f64 = phi.last().copied().unwrap_or(a);
        let mut d = a - prev;
        while d > pi {
            d -= 2.0 * pi;
        }
        while d < -pi {
            d += 2.0 * pi;
        }
        phi.push(prev + d);
    }
    let rate = (phi.last().unwrap() - phi[0]) / res.time.last().unwrap();
    assert!(rel(rate.abs(), hn / i1) < 1e-2, "precession {rate} rad/s vs {}", hn / i1);
}
