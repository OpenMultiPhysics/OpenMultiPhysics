//! A body with "Given mass and inertia" bound to a mesh asset whose centroid is away from the body reference point: the
//! centre of mass is the centroid of the asset and the given inertia is about it with its axes parallel to the body axes
//! (no rotation to principal axes, no reordering of the diagonal terms).
//!
//! Body of mass m = 2 kg, inertia (I_xx, I_yy, I_zz) = (0.12, 0.05, 0.20) kg m^2 about the centre of mass, whose asset is a
//! 0.05 x 0.05 x 0.3 m box with its centre at z = -d = -0.25 m below the reference point, hinged at the reference point
//! (revolute joint at the origin). Small swings of 3 degrees about the hinge axis are those of a compound pendulum
//! (parallel axis theorem):
//!   T = 2 pi sqrt((I_c + m d^2) / (m g d)) (1 + theta0^2/16),
//! with I_c = I_yy = 0.05 for a hinge along y (T = 1.187 s) and I_c = I_xx = 0.12 for a hinge along x (T = 1.404 s); the
//! (1 + theta0^2/16) term is the finite-amplitude correction of the pendulum period (theta0 = 3 degrees: 1.7e-4). Source:
//! Goldstein, Classical Mechanics, ch. 1; Meriam & Kraige, Dynamics, compound pendulum.
//! A wrong centre of mass (the reference point) would give no restoring torque; the scaled-inertia mode of the same asset
//! (inertia of the uniform box, T = 1.06 s) and a permuted inertia are 10 % - 24 % away, so the tolerance of 0.5 % separates
//! them clearly. It is set by the HHT integrator at dt = 1 ms and 3-degree sampling of the crossings (the runs gave +0.12 %
//! and +0.21 %, the period elongation of HHT with numerical damping), the same as in compound_pendulum_period.

use crate::common::*;

fn swing_period(hinge_axis: [f64; 3], rot: [f64; 3], channel_name: &str, ic: f64) -> (f64, f64) {
    let (m, d, amp) = (2.0f64, 0.25f64, 3.0f64);
    let mut bld = B::new("pendulum", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let rod = bld.add(
        "body",
        "Rod",
        200.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m)),
            ("inertia", v3(0.12, 0.05, 0.20)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("rot", v3(rot[0], rot[1], rot[2])),
        ],
    );
    bld.set_geom(rod, box_asset("Rod", [0.0, 0.0, -d], [0.05, 0.05, 0.3], [0.0; 3]));
    let h = bld.add(
        "revolute",
        "Hinge",
        100.0,
        0.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(hinge_axis[0], hinge_axis[1], hinge_axis[2])),
        ],
    );
    bld.con(h, "A", rod, "frame");
    bld.con(h, "B", gnd, "frame");
    let mut p = bld.p;
    p.study.t_end = 8.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 2e-3;
    p.study.integrator = Integrator::Hht;
    let r = run(&p, 0);
    let w = channel(&r, "Rod", channel_name);
    let t_num = period(&r.time, &w, 0.0);
    let th = amp.to_radians();
    let t_exact = 2.0 * std::f64::consts::PI * ((ic + m * d * d) / (m * 9.81 * d)).sqrt() * (1.0 + th * th / 16.0);
    (t_num, t_exact)
}

#[test]
fn body_given_mass_inertia_com_at_centroid() {
    // hinge along y: the inertia about the axis is I_yy
    let (t, exact) = swing_period([0.0, 1.0, 0.0], [0.0, 3.0, 0.0], "angular velocity y", 0.05);
    assert!(rel(t, exact) < 5e-3, "hinge along y: period {t} s vs {exact} s (I_c = I_yy = 0.05)");
    // hinge along x: the inertia about the axis is I_xx (no reordering of the principal axes)
    let (t, exact) = swing_period([1.0, 0.0, 0.0], [3.0, 0.0, 0.0], "angular velocity x", 0.12);
    assert!(rel(t, exact) < 5e-3, "hinge along x: period {t} s vs {exact} s (I_c = I_xx = 0.12)");
}
