//! Hydrodynamic Added Mass (`hydro_added_mass`, ChLoadHydrodynamics): the added mass m_a joins the body mass m in the
//! equation of motion, so a body on a spring of stiffness k oscillates at ω = sqrt(k / (m + m_a)), lower than sqrt(k/m) by
//! the factor sqrt(m / (m + m_a)). Source: Newton's second law with the added-mass force -m_a·a (Newman, Marine
//! Hydrodynamics, ch. 4).
//!
//! Body m = 1 kg on a prismatic guide, linear spring k = 400 N/m (rest length 1 m, no damping), released at rest 0.1 m
//! stretched, no gravity, added mass (2, 4, 8) kg along x, y, z. Along each axis the exact motion is
//! x(t) = 1 + 0.1·cos(ω t), ω = sqrt(400/(1 + m_a)) = 11.55, 8.94, 6.67 rad/s; without the added mass ω would be 20 rad/s.
//! Cases: absolute coefficient axes along x, y and z (the body also yawed 90° for y, the absolute axes do not follow
//! it), and body-frame coefficients for the body yawed 90° about z, whose body x axis points along world y (so the world y
//! motion sees the x coefficient, 2 kg).
//! Tolerance: 1e-3 m (1 % of the amplitude) on every output sample over 4 s, i.e. a frequency error below 0.04 % at the
//! end; HHT with dt = 0.5 ms has a frequency error of order (ω·dt)²/24 ~ 1e-6, and the runs agreed to 1e-4 m at t = 4 s.

use crate::common::*;

/// World axis `axis` (0, 1, 2) oscillator of a 1 kg body with added mass `m_a` ("Inertial (absolute)" or "Body" axes)
/// and body yaw `yaw` [deg]. Returns the results.
fn oscillator(axis: usize, m_a: [f64; 3], frame: &str, yaw: f64) -> CaseResult {
    let mut u = [0.0; 3];
    u[axis] = 1.0;
    let at = |s: f64| v3(s * u[0], s * u[1], s * u[2]);
    let mut bld = B::new("added mass", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let mass = bld.add(
        "body",
        "Mass",
        100.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(1.0)),
            ("pos", at(1.1)),
            ("rot", v3(0.0, 0.0, yaw)),
        ],
    );
    bld.set_geom(mass, sphere_asset("Mass", [0.0; 3], 0.05));
    let guide = bld.add("prismatic", "Guide", 100.0, 100.0, &[("axis", at(1.0))]);
    bld.con(guide, "A", mass, "frame");
    bld.con(guide, "B", gnd, "frame");
    // the spring is stretched by 0.1 m at the start: its second end is on the body at its initial position
    let sp = bld.add(
        "tsda",
        "Spring",
        0.0,
        100.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("pb", at(1.1)), ("k", n(400.0)), ("c", n(0.0)), ("l0", n(1.0))],
    );
    bld.con(sp, "A", gnd, "frame");
    bld.con(sp, "B", mass, "frame");
    let ha =
        bld.add("hydro_added_mass", "Added", 200.0, 0.0, &[("m", v3(m_a[0], m_a[1], m_a[2])), ("frame", ch(frame))]);
    bld.con(ha, "body", mass, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 4.0;
    p.study.dt = 5e-4;
    p.study.out_dt = 2e-3;
    p.study.integrator = Integrator::Hht;
    run(&p, 0)
}

#[test]
fn hydro_added_mass_oscillator() {
    let m_a = [2.0, 4.0, 8.0];
    let cases: [(&str, usize, &str, f64, f64); 4] = [
        ("x, absolute axes", 0, "Inertial (absolute)", 0.0, m_a[0]),
        ("y, absolute axes, body yawed 90°", 1, "Inertial (absolute)", 90.0, m_a[1]),
        ("z, absolute axes", 2, "Inertial (absolute)", 0.0, m_a[2]),
        ("y, body axes, body yawed 90° (body x along world y)", 1, "Body", 90.0, m_a[0]),
    ];
    let mut fails = vec![];
    for (what, axis, frame, yaw, added) in cases {
        let r = oscillator(axis, m_a, frame, yaw);
        let pos = channel(&r, "Mass", ["position x", "position y", "position z"][axis]);
        let w = (400.0 / (1.0 + added)).sqrt();
        let worst = r.time.iter().zip(&pos).map(|(t, x)| (x - (1.0 + 0.1 * (w * t).cos())).abs()).fold(0.0, f64::max);
        if worst >= 1e-3 {
            fails.push(format!(
                "{what}: largest deviation {worst:.2e} m from 1 + 0.1·cos(ωt), ω = sqrt(k/(m + {added})) = {w:.3} rad/s"
            ));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
