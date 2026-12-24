//! Classic Atwood machine using `spatial_tendon` routed through fixed frictionless pinhole eyelets.
use crate::prelude::*;
use std::f64::consts::PI;

// Physical parameters (SI):
// Lighter rising mass m1 = 1.0 kg at (-D, 0, Z0), heavier falling mass m2 = 2.0 kg at (+D, 0, Z0),
// linked by a stiff, critically damped elastic spatial_tendon routed through two fixed frictionless
// pinhole eyelets (mu = 0) mounted on a fixed overhead crossbar at (-D, 0, 0) and (+D, 0, 0) so
// both hanging strands remain strictly vertical (zero cosine loss, total wrap angle = pi/2 + pi/2 = pi rad).
// Axial reduced mass m_red = m1*m2/(m1 + m2) = 0.6667 kg; k = 50 kN/m, c = 360 N*s/m ->
// static/dynamic stretch T/k = 0.26 mm, omega_n = 273.9 rad/s, zeta = 0.986 (settles in ~15 ms).
const M1: f64 = 1.0;
const M2: f64 = 2.0;
const HALF_SPAN: f64 = 0.12;
const Z0: f64 = -1.50;
const G: f64 = 9.81;

/// Crossbar above the eyelet points with one tilted guide ring at each, in the frame of the eyelet body.
fn eyelet_asset() -> GeometryAsset {
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let block = |x: f64, z: f64, size: [f64; 3]| GeomOp::Box {
        center: pv3([x, 0.0, z]),
        size: pv3(size),
        rot_deg: pv3([0.0; 3]),
    };
    let ring = |x: f64, ax: f64| GeomOp::Torus {
        center: pv3([x, 0.0, 0.0]),
        axis: pv3([ax, 0.0, c]),
        major: pnum(0.014),
        minor: pnum(0.0045),
    };
    cad_union(
        "Eyelet",
        vec![
            ("Crossbar", block(0.0, 0.052, [0.48, 0.06, 0.03])),
            ("Left shank", block(-HALF_SPAN - 0.014, 0.026, [0.009, 0.014, 0.04])),
            ("Right shank", block(HALF_SPAN + 0.014, 0.026, [0.009, 0.014, 0.04])),
            ("Left ring", ring(-HALF_SPAN, c)),
            ("Right ring", ring(HALF_SPAN, -c)),
        ],
    )
}

/// Classic Atwood machine verifying frictionless `pinhole` tendon routing (`spatial_tendon`).
///
/// Analytic reference (m1 = 1.0 kg, m2 = 2.0 kg, mu = 0, g = 9.81 m/s^2):
/// - Constant acceleration:
///     a = g * (m2 - m1) / (m1 + m2) = 9.81 * (2.0 - 1.0) / (1.0 + 2.0) = 3.2700 m/s^2.
/// - Uniform cable tension (zero friction at both 90 deg pinhole eyelets):
///     T = 2 * m1 * m2 * g / (m1 + m2) = 2 * 1.0 * 2.0 * 9.81 / 3.0 = 13.0800 N
///     (`AtwoodTendon | tension_start` = `AtwoodTendon | tension_end` = 13.08 N, `capstan_ratio` = 1.0).
/// - Total wrap angle across the two 90 deg pinholes: `AtwoodTendon | wrap_angle` = pi = 3.1416 rad.
/// - Over t_end = 0.80 s: speed reaches |v| = a * t = 2.616 m/s and displacement reaches
///   |Delta z| = 0.5 * a * t^2 = 1.0464 m (Mass1 rises from -1.50 m to -0.4536 m; Mass2 falls to -2.5464 m).
pub fn build() -> Project {
    let a_exact = G * (M2 - M1) / (M1 + M2);
    let t_exact = 2.0 * M1 * M2 * G / (M1 + M2);
    let v_end = a_exact * 0.80;
    let dz_end = 0.5 * a_exact * 0.80 * 0.80;

    let mut b = B::new(
        "Atwood machine - pinhole-routed spatial tendon",
        &format!(
            "Classic Atwood machine built with a pure-Rust Spatial Tendon (spatial_tendon) connecting \
             a rising mass m1 = {M1:.1} kg (Mass1) and a falling mass m2 = {M2:.1} kg (Mass2), each \
             constrained to vertical motion by a Prismatic Joint. The tendon routes through two fixed \
             frictionless pinhole eyelets (kind = 'pinhole', mu = 0) at x = +- {HALF_SPAN:.2} m on an \
             overhead crossbar (Eyelet) so both hanging strands remain strictly vertical with a total \
             deflection angle of pi/2 + pi/2 = pi rad (180 deg). Axial stiffness k = 50 kN/m and \
             damping c = 360 N·s/m give a critically damped axial mode (zeta = 0.99, stretch 0.26 mm, \
             settling in ~15 ms). Analytic check (g = {G:.2} m/s²): exact acceleration is \
             a = g·(m2 − m1)/(m1 + m2) = {a_exact:.3} m/s², uniform cable tension is \
             T = 2·m1·m2·g/(m1 + m2) = {t_exact:.2} N (tension_start = tension_end = {t_exact:.2} N, \
             capstan_ratio = 1.0, wrap_angle = {pi:.4} rad), and at t = 0.80 s the masses reach \
             |v| = {v_end:.3} m/s and |Δz| = {dz_end:.4} m. The masses are drawn as cylindrical weights (mass \
             properties of 0.10 m and 0.12 m cubes), the eyelets as guide rings under a crossbar. Plot AtwoodTendon | tension_start, \
             tension_end, wrap_angle and Mass2 | velocity z, acceleration z.",
            pi = PI,
        ),
    );

    b.note(
        60.0,
        20.0,
        "Frictionless pinhole-routed Atwood machine (m1 = 1 kg, m2 = 2 kg): exact a = g(m2-m1)/(m1+m2) = 3.27 m/s² and T = 2 m1 m2 g/(m1+m2) = 13.08 N.",
    );

    let frame = b.add("ground", "Frame", 380.0, 380.0, &[]);
    let floor = b.add("floor", "Floor", 380.0, 480.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -2.80], [1.20, 0.80, 0.10], [0.0; 3]));

    // Fixed overhead crossbar carrying the two frictionless pinhole eyelets + grounded support posts
    let eyelet =
        b.add("body", "Eyelet", 380.0, 120.0, &[("mass", n(2.0)), ("pos", v3(0.0, 0.0, 0.0)), ("fixed", yes())]);
    b.set_geom(eyelet, eyelet_asset());
    b.p.comp_mut(eyelet).unwrap().material = Some("steel_s355".into());

    for (name, x_post, x_ui) in [("PostLeft", -0.21_f64, 120.0_f32), ("PostRight", 0.21_f64, 640.0_f32)] {
        let post = b.add("body", name, x_ui, 120.0, &[("fixed", yes()), ("pos", v3(x_post, 0.0, 0.0))]);
        b.set_geom(post, cyl_asset(name, [0.0, 0.0, -2.75], [0.0, 0.0, 0.075], 0.022));
        b.p.comp_mut(post).unwrap().material = Some("steel_s355".into());
    }

    // Lighter rising mass m1 = 1.0 kg on the left vertical guide
    let mass1 = b.add(
        "body",
        "Mass1",
        120.0,
        250.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M1)),
            ("inertia", v3(M1 * 0.02 / 12.0, M1 * 0.02 / 12.0, M1 * 0.02 / 12.0)),
            ("pos", v3(-HALF_SPAN, 0.0, Z0)),
        ],
    );
    b.p.comp_mut(mass1).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, mass1, "joint_weight_100");

    // Heavier falling mass m2 = 2.0 kg on the right vertical guide
    let mass2 = b.add(
        "body",
        "Mass2",
        640.0,
        250.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M2)),
            ("inertia", v3(M2 * 0.0288 / 12.0, M2 * 0.0288 / 12.0, M2 * 0.0288 / 12.0)),
            ("pos", v3(HALF_SPAN, 0.0, Z0)),
        ],
    );
    b.p.comp_mut(mass2).unwrap().material = Some("brass_c360".into());
    import_step(&mut b, mass2, "joint_weight_130");

    // Vertical prismatic guides keep both masses strictly vertical along Z
    let guide1 =
        b.add("prismatic", "Guide1", 240.0, 350.0, &[("pos", v3(-HALF_SPAN, 0.0, Z0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let guide2 =
        b.add("prismatic", "Guide2", 520.0, 350.0, &[("pos", v3(HALF_SPAN, 0.0, Z0)), ("axis", v3(0.0, 0.0, 1.0))]);

    b.con(guide1, "A", mass1, "frame");
    b.con(guide1, "B", frame, "frame");
    b.con(guide2, "A", mass2, "frame");
    b.con(guide2, "B", frame, "frame");

    // Routed tendon: Mass1 anchor -> left pinhole -> right pinhole -> Mass2 anchor
    let path_json = format!(
        r#"[{{"kind":"anchor","body":"Mass1","pos":[0.0,0.0,0.0]}},{{"kind":"pinhole","body":"Eyelet","pos":[{x_l},0.0,0.0],"mu":0.0}},{{"kind":"pinhole","body":"Eyelet","pos":[{x_r},0.0,0.0],"mu":0.0}},{{"kind":"anchor","body":"Mass2","pos":[0.0,0.0,0.0]}}]"#,
        x_l = -HALF_SPAN,
        x_r = HALF_SPAN,
    );

    let _tendon = b.add(
        "spatial_tendon",
        "AtwoodTendon",
        380.0,
        240.0,
        &[
            ("path_json", txt(&path_json)),
            ("stiffness", n(5.0e4)),
            ("damping", n(360.0)),
            ("rest_length", n(0.0)),
            ("v_eps", n(1.0e-3)),
            ("winch_radius", n(0.02)),
            ("payout", fc(0.0)),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 0.80;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    b.p
}
