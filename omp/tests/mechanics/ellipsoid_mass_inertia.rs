//! Mass and inertia of an ellipsoid body (no gravity, no contact):
//! m = ρ·4/3·π·a·b·c, I_x = m·(b² + c²)/5, I_y = m·(a² + c²)/5, I_z = m·(a² + b²)/5.
//!
//! - kinetic energy ½·m·v² and ½·ωᵀ·R·J·Rᵀ·ω for spins about the body axes and for a rotated body;
//! - torque-free precession of a prolate ellipsoid (HHT): the world angular velocity turns about the
//!   angular momentum L at Ω_p = |L|/I₁, and |ω| stays constant;
//! - the same spin with the default integrator (Euler implicit, linearized): the gyroscopic torque is
//!   integrated with an energy-conserving step, so |ω| stays constant and the precession rate is right
//!   (integrated explicitly, as it used to be, the nutation grew by exp(½·Ω²·dt·t): ×25 in 2 s at 300 rad/s).

use crate::common::*;

fn ellipsoid(s: [f64; 3], rho: f64, rot: [f64; 3], vel: [f64; 3], angvel: [f64; 3]) -> Project {
    let mut bld = B::new("ellipsoid", "");
    let e = bld.add(
        "body",
        "E",
        0.0,
        0.0,
        &[
            ("density", n(rho)),
            ("rot", v3(rot[0], rot[1], rot[2])),
            ("vel", v3(vel[0], vel[1], vel[2])),
            ("angvel", v3(angvel[0], angvel[1], angvel[2])),
        ],
    );
    bld.set_geom(
        e,
        GeometryAsset {
            name: "E".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::Ellipsoid {
                center: omp::geom::v3_num([0.0; 3]),
                semi: omp::geom::v3_num(s),
            })],
            ..Default::default()
        },
    );
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1e-3;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    p
}

fn rot_matrix(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

#[test]
fn ellipsoid_mass_inertia() {
    let pi = std::f64::consts::PI;
    let (s, rho) = ([0.05, 0.08, 0.12], 2700.0);
    let m = rho * 4.0 / 3.0 * pi * s[0] * s[1] * s[2];
    let j = [
        m * (s[1] * s[1] + s[2] * s[2]) / 5.0,
        m * (s[0] * s[0] + s[2] * s[2]) / 5.0,
        m * (s[0] * s[0] + s[1] * s[1]) / 5.0,
    ];
    let ke0 = |p: &Project| channel(&run(p, 0), "E", "kinetic energy")[0];

    // mass: ½·m·v²
    let ke = ke0(&ellipsoid(s, rho, [0.0; 3], [2.0, 0.0, 0.0], [0.0; 3]));
    assert!(rel(ke, 0.5 * m * 4.0) < 1e-6, "translational energy {ke} J vs ½·m·v² = {} J (m = {m} kg)", 2.0 * m);

    // principal moments: spin about each body axis
    for k in 0..3 {
        let mut w = [0.0; 3];
        w[k] = 10.0;
        let ke = ke0(&ellipsoid(s, rho, [0.0; 3], [0.0; 3], w));
        assert!(rel(ke, 0.5 * j[k] * 100.0) < 1e-6, "axis {k}: rotational energy {ke} J vs ½·I·ω² = {} J", 50.0 * j[k]);
    }

    // rotated body, general spin: ½·ωᵀ·R·J·Rᵀ·ω
    let (rot, w) = ([30.0, 40.0, 50.0], [3.0, -5.0, 7.0]);
    let r = rot_matrix(omp::assemble::euler_quat(rot));
    let wb: Vec<f64> = (0..3).map(|i| (0..3).map(|k| r[k][i] * w[k]).sum()).collect();
    let exact = 0.5 * (0..3).map(|i| j[i] * wb[i] * wb[i]).sum::<f64>();
    let ke = ke0(&ellipsoid(s, rho, rot, [0.0; 3], w));
    assert!(rel(ke, exact) < 1e-6, "rotated body: rotational energy {ke} J vs {exact} J");

    // torque-free precession of a prolate ellipsoid tilted 10° about X, spun about the world Z axis
    let sp = [0.03, 0.03, 0.06];
    let mp = rho * 4.0 / 3.0 * pi * sp[0] * sp[1] * sp[2];
    let (i1, i3) = (mp * (sp[0] * sp[0] + sp[2] * sp[2]) / 5.0, mp * 2.0 * sp[0] * sp[0] / 5.0);
    let tilt = 10f64.to_radians();
    let w0 = 100.0;
    // body-frame ω = (0, w0·sin, w0·cos): L = (0, I1·w0·sin, I3·w0·cos)
    let l = ((i1 * w0 * tilt.sin()).powi(2) + (i3 * w0 * tilt.cos()).powi(2)).sqrt();
    let omega_p = l / i1;
    let mut p = ellipsoid(sp, rho, [10.0, 0.0, 0.0], [0.0; 3], [0.0, 0.0, w0]);
    p.study.integrator = Integrator::Hht;
    p.study.t_end = 0.5;
    p.study.dt = 2e-5;
    p.study.out_dt = 2e-5;
    let r = run(&p, 0);
    let wx = channel(&r, "E", "angular velocity x");
    let wn = channel(&r, "E", "angular speed |ω|");
    let t_p = period(&r.time, &wx, 0.0);
    assert!(
        rel(2.0 * pi / t_p, omega_p) < 0.01,
        "precession rate {} rad/s vs |L|/I₁ = {omega_p} rad/s",
        2.0 * pi / t_p
    );
    let drift = wn.iter().map(|x| (x - w0).abs()).fold(0.0, f64::max);
    assert!(drift < 1e-3 * w0, "|ω| drifts by {drift} rad/s (torque-free spin)");

    // default integrator, five times the step: no energy gain from the gyroscopic term, same precession
    let mut lin = p.clone();
    lin.study.integrator = Integrator::EulerImplicitLinearized;
    lin.study.dt = 1e-4;
    lin.study.out_dt = 1e-4;
    lin.study.t_end = 2.0;
    let r = run(&lin, 0);
    let wx = channel(&r, "E", "angular velocity x");
    let wn = channel(&r, "E", "angular speed |ω|");
    let t_p = period(&r.time, &wx, 0.0);
    assert!(
        rel(2.0 * pi / t_p, omega_p) < 0.01,
        "linearized Euler: precession rate {} rad/s vs |L|/I₁ = {omega_p} rad/s",
        2.0 * pi / t_p
    );
    let drift = wn.iter().map(|x| (x - w0).abs()).fold(0.0, f64::max);
    assert!(drift < 1e-3 * w0, "linearized Euler: |ω| drifts by {drift} rad/s over 2 s (torque-free spin)");
}
