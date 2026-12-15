//! Capstan Atwood machine benchmark verifying Euler-Eytelwein friction with `spatial_tendon`.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};
use std::f64::consts::PI;

// Physical parameters (SI):
// Lighter rising mass m1 = 1.0 kg at x = -R = -0.10 m, z0 = -1.60 m;
// Heavier falling mass m2 = 5.0 kg at x = +R = +0.10 m, z0 = -1.60 m;
// Fixed horizontal circular capstan drum centered at (0, 0, 0) along +Y, radius R = 0.10 m,
// Coulomb friction coefficient mu = 0.25, exact 180 deg (pi rad) wrap angle over the top.
// Stiff, critically damped elastic tendon (k = 50 kN/m, c = 400 N*s/m -> axial stretch ~ 0.44 mm,
// zeta ~ 0.98) with smooth slip regularization v_eps = 1e-3 m/s.
const M1: f64 = 1.0;
const M2: f64 = 5.0;
const R_DRUM: f64 = 0.10;
const Z0: f64 = -1.60;
const MU: f64 = 0.25;
const G: f64 = 9.81;

/// Capstan Atwood machine exercising pure-Rust `spatial_tendon` roller wrapping and Euler-Eytelwein
/// capstan friction (Euler 1762; Eytelwein 1832).
///
/// Analytic reference (m1 = 1.0 kg, m2 = 5.0 kg, mu = 0.25, theta = pi rad, g = 9.81 m/s^2):
/// - Exact Euler-Eytelwein tension ratio:
///     T2 / T1 = exp(mu * pi) = exp(0.25 * pi) = 2.193280 (`CapstanTendon | capstan_ratio` = 2.1933).
/// - Exact constant acceleration (inextensible limit, once |v_slip| >> v_eps = 1e-3 m/s):
///     a = g * (m2 - m1 * exp(mu * pi)) / (m2 + m1 * exp(mu * pi))
///       = 9.81 * (5.0 - 2.193280) / (5.0 + 2.193280) = 3.8277 m/s^2.
/// - Exact steady tensions:
///     T1 = m1 * (g + a) = 13.638 N (`CapstanTendon | tension_start`),
///     T2 = m2 * (g - a) = 29.911 N (`CapstanTendon | tension_end`).
/// - Over t_end = 0.80 s: speed reaches v = a * t = 3.062 m/s, displacement Delta_z = 0.5 * a * t^2
///   = 1.225 m (Mass1 rises from -1.60 m to -0.375 m, staying clear of the drum; Mass2 falls to -2.825 m).
pub fn build() -> Project {
    let mut b = B::new(
        "Capstan Atwood machine - Euler-Eytelwein tendon benchmark",
        "Classic Atwood machine with a pure-Rust Spatial Tendon (spatial_tendon) wrapped exactly \
         180 deg (pi rad) over a fixed horizontal circular capstan roller (Capstan, radius R = 0.10 m, \
         Coulomb friction mu = 0.25, axis +Y) connecting a rising mass m1 = 1.0 kg (Mass1) and a \
         falling mass m2 = 5.0 kg (Mass2), each guided vertically by a Prismatic Joint. Tendon \
         stiffness k = 50 kN/m and damping c = 400 N·s/m give a critically damped axial mode \
         (stretch ~0.44 mm, settling in ~16 ms) with smooth slip regularization v_eps = 1e-3 m/s. \
         Analytic check (Euler 1762; Eytelwein 1832; g = 9.81 m/s^2): wrap angle is exactly pi = \
         3.1416 rad; once slipping (t > 0.05 s), capstan_ratio = T2 / T1 = exp(mu * pi) = 2.1933, \
         constant acceleration is a = g * (m2 - m1 * exp(mu * pi)) / (m2 + m1 * exp(mu * pi)) = \
         3.828 m/s^2, tensions are T1 = m1*(g + a) = 13.64 N and T2 = m2*(g - a) = 29.91 N, and \
         at t = 0.80 s the masses reach |v| = 3.062 m/s and |Delta z| = 1.225 m. Plot \
         CapstanTendon | capstan_ratio, tension_start, tension_end, wrap_angle and Mass2 | velocity z.",
    );

    b.note(
        60.0,
        20.0,
        "Spatial Tendon wraps 180 deg around fixed Capstan roller (mu = 0.25 -> exp(mu*pi) = 2.1933) between Mass1 (1 kg, rising) and Mass2 (5 kg, falling): a = 3.828 m/s^2, T1 = 13.64 N, T2 = 29.91 N.",
    );

    let frame = b.add("ground", "Frame", 380.0, 380.0, &[]);

    // Fixed circular capstan drum at the origin (axis along +Y, radius R = 0.10 m)
    let capstan = b.add(
        "body",
        "Capstan",
        380.0,
        130.0,
        &[
            ("mass", n(5.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("fixed", yes()),
        ],
    );
    b.set_geom(
        capstan,
        cyl_asset("Capstan", [0.0, -0.06, 0.0], [0.0, 0.06, 0.0], R_DRUM),
    );

    // Lighter rising mass m1 = 1.0 kg on the left tangent (-R)
    let mass1 = b.add(
        "body",
        "Mass1",
        120.0,
        260.0,
        &[("mass", n(M1)), ("pos", v3(-R_DRUM, 0.0, Z0))],
    );
    b.set_geom(mass1, box_asset("Mass1", [0.0; 3], [0.10, 0.10, 0.10], [0.0; 3]));

    // Heavier falling mass m2 = 5.0 kg on the right tangent (+R)
    let mass2 = b.add(
        "body",
        "Mass2",
        640.0,
        260.0,
        &[("mass", n(M2)), ("pos", v3(R_DRUM, 0.0, Z0))],
    );
    b.set_geom(mass2, box_asset("Mass2", [0.0; 3], [0.14, 0.14, 0.14], [0.0; 3]));

    // Vertical prismatic guides so both masses accelerate cleanly along Z without lateral swing
    let guide1 = b.add(
        "prismatic",
        "Guide1",
        240.0,
        350.0,
        &[("pos", v3(-R_DRUM, 0.0, Z0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    let guide2 = b.add(
        "prismatic",
        "Guide2",
        520.0,
        350.0,
        &[("pos", v3(R_DRUM, 0.0, Z0)), ("axis", v3(0.0, 0.0, 1.0))],
    );

    b.con(guide1, "A", mass1, "frame");
    b.con(guide1, "B", frame, "frame");
    b.con(guide2, "A", mass2, "frame");
    b.con(guide2, "B", frame, "frame");

    // Routed tendon: Mass1 anchor -> 180 deg clockwise-in-XZ (side=+1 about +Y) capstan roller -> Mass2 anchor
    let path_json = format!(
        r#"[{{"kind":"anchor","body":"Mass1","pos":[0.0,0.0,0.0]}},{{"kind":"roller","body":"Capstan","pos":[0.0,0.0,0.0],"axis":[0.0,1.0,0.0],"radius":{R_DRUM},"mu":{MU},"side":1,"capstan":true}},{{"kind":"anchor","body":"Mass2","pos":[0.0,0.0,0.0]}}]"#
    );

    let _tendon = b.add(
        "spatial_tendon",
        "CapstanTendon",
        380.0,
        245.0,
        &[
            ("path_json", txt(&path_json)),
            ("stiffness", n(5.0e4)),
            ("damping", n(400.0)),
            ("rest_length", n(0.0)),
            ("v_eps", n(1.0e-3)),
            ("winch_radius", n(0.02)),
            ("payout", fc(0.0)),
        ],
    );

    let _ratio_expected = (MU * PI).exp();

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 0.8;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    b.p
}
