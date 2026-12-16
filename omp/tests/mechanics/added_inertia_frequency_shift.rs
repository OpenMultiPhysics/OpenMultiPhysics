//! Added inertia (ChLoadBodyInertia) lowers the natural frequency of a body on a spring exactly as if the added mass
//! and moment of inertia were part of the body: ω = √(k / (M + m_a)) for a guided mass on a linear spring, and
//! ω = √(k_t / (J + J_a)) for a hinged body on a rotational spring (added mass at the centre of mass, offset 0).
//! Source: undamped single-degree-of-freedom oscillator, ω² = stiffness / total inertia.
//!
//! Translation: M = 2 kg + m_a = 3 kg on k = 800 N/m (tsda, rest length 0.5 m, prismatic guide along z), started at
//! 1 m/s: ω = √(800/5) = 12.649 rad/s (period 0.49673 s; without the added mass 0.31416 s), amplitude v₀/ω = 79.06 mm.
//! Rotation: J = 0.5 kg·m² + J_a = 0.3 kg·m² on k_t = 50 N·m/rad (rsda), started at 2 rad/s: ω = √(50/0.8) = 7.906 rad/s
//! (period 0.79477 s; without 0.62832 s).
//! Numerics: HHT with dt = 0.2 ms, output every 1 ms: the half period (spacing of the zero crossings of the
//! displacement) agrees to 1e-3 and the amplitude to 5e-3 (sampling of the peak).

use crate::common::*;

fn zero_crossings(t: &[f64], y: &[f64]) -> Vec<f64> {
    (0..y.len() - 1)
        .filter(|&i| y[i] * y[i + 1] < 0.0)
        .map(|i| t[i] + (t[i + 1] - t[i]) * y[i].abs() / (y[i].abs() + y[i + 1].abs()))
        .collect()
}

fn study(p: &mut Project) {
    p.study.gravity = [0.0; 3];
    p.study.integrator = Integrator::Hht;
    p.study.t_end = 2.0;
    p.study.dt = 2e-4;
    p.study.out_dt = 1e-3;
}

#[test]
fn added_mass_lowers_spring_frequency() {
    let (m0, ma, k, v0) = (2.0f64, 3.0f64, 800.0f64, 1.0f64);
    let mut bld = B::new("added mass on a spring", "");
    let body = bld.add(
        "body",
        "Mass",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("vel", v3(0.0, 0.0, v0)),
        ],
    );
    let guide = bld.add("prismatic", "Guide", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let spring = bld.add(
        "tsda",
        "Spring",
        100.0,
        100.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, -0.5)), ("k", n(k)), ("c", n(0.0)), ("l0", n(0.5))],
    );
    let load = bld.add(
        "added_inertia",
        "Payload",
        0.0,
        100.0,
        &[("mass", n(ma)), ("offset", v3(0.0, 0.0, 0.0)), ("ixx", v3(0.0, 0.0, 0.0)), ("ixy", v3(0.0, 0.0, 0.0))],
    );
    bld.con(guide, "A", body, "frame");
    bld.con(spring, "A", body, "frame");
    bld.con(load, "body", body, "frame");
    let mut p = bld.p;
    study(&mut p);
    let r = run(&p, 0);
    let z = channel(&r, "Mass", "position z");
    let w = (k / (m0 + ma)).sqrt();
    let half = std::f64::consts::PI / w;
    let cross = zero_crossings(&r.time, &z);
    assert!(cross.len() >= 6, "too few oscillations");
    for c in cross.windows(2) {
        assert!(
            rel(c[1] - c[0], half) < 1e-3,
            "half period {} s vs π/√(k/(M + m_a)) = {half} s (without m_a: {})",
            c[1] - c[0],
            std::f64::consts::PI / (k / m0).sqrt()
        );
    }
    let amp = z.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    assert!(rel(amp, v0 / w) < 5e-3, "amplitude {amp} m vs v₀/ω = {}", v0 / w);
}

#[test]
fn added_moment_of_inertia_lowers_torsional_frequency() {
    let (j0, ja, kt, w0) = (0.5f64, 0.3f64, 50.0f64, 2.0f64);
    let mut bld = B::new("added inertia on a torsion spring", "");
    let body = bld.add(
        "body",
        "Rotor",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.1, 0.1, j0)),
            ("angvel", v3(0.0, 0.0, w0)),
        ],
    );
    let hinge = bld.add("revolute", "Hinge", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let spring = bld.add(
        "rsda",
        "Spring",
        100.0,
        100.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("k", n(kt)), ("c", n(0.0))],
    );
    let load = bld.add(
        "added_inertia",
        "Payload",
        0.0,
        100.0,
        &[("mass", n(0.0)), ("offset", v3(0.0, 0.0, 0.0)), ("ixx", v3(0.0, 0.0, ja)), ("ixy", v3(0.0, 0.0, 0.0))],
    );
    bld.con(hinge, "A", body, "frame");
    bld.con(spring, "A", body, "frame");
    bld.con(load, "body", body, "frame");
    let mut p = bld.p;
    study(&mut p);
    let r = run(&p, 0);
    let th = channel(&r, "Spring", "angle");
    let w = (kt / (j0 + ja)).sqrt();
    let half = std::f64::consts::PI / w;
    let cross = zero_crossings(&r.time, &th);
    assert!(cross.len() >= 4, "too few oscillations");
    for c in cross.windows(2) {
        assert!(
            rel(c[1] - c[0], half) < 1e-3,
            "half period {} s vs π/√(k/(J + J_a)) = {half} s (without J_a: {})",
            c[1] - c[0],
            std::f64::consts::PI / (kt / j0).sqrt()
        );
    }
    let amp = th.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    assert!(rel(amp, w0 / w) < 5e-3, "amplitude {amp} rad vs θ̇₀/ω = {}", w0 / w);
}
