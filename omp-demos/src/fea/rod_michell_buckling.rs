//! Tensioned IGA Cosserat rod twisted past Michell's critical buckling torque T_cr = 2*sqrt(E*I*F_t).
use crate::prelude::*;
use std::f64::consts::PI;

/// Straight circular elastomer/polymer IGA Cosserat rod (`ChElementBeamIGA`, cubic B-spline, 40 spans)
/// under axial tension `F_t = 3.5 N` twisted smoothly past Michell's helical buckling torque.
///
/// Analytic check (Greenhill 1883; Michell 1890; Thompson & Champneys 1996):
/// - `L = 1.0 m`, `d = 0.010 m`, `E = 200 MPa`, `nu = 0.30`, `G = 76.923 MPa`
/// - `I = pi*d^4/64 = 4.9087e-10 m^4`, `E*I = 0.098175 N*m^2`, `G*J = 0.075519 N*m^2`
/// - Axial tension `F_t = 3.5 N` (`F_t*L^2/(E*I) = 35.65`)
/// - Infinite-rod Michell critical torque `T_cr = 2 * sqrt(E*I*F_t) = 1.172 N*m` (`theta_cr = 15.52 rad`)
/// - Clamped-clamped finite-length buckling torque `T_cr,cc ≈ sqrt(T_cr^2 + (8.987*E*I/L)^2) = 1.467 N*m`
///   (`theta_cr,cc ≈ 19.4 rad`); a tiny 5 mN lateral imperfection keeps lateral deflection `< 0.5 mm`
///   below `T_cr` and triggers rapid helical pop-out once the driven twist (`0 -> 26 rad`) exceeds `T_cr,cc`.
pub fn build() -> Project {
    let length = 1.0;
    let d: f64 = 0.010;
    let e_mod = 2.0e8;
    let nu = 0.30;
    let rho = 1150.0;
    let f_t = 3.5; // axial tension [N]
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let i_bend = PI * d.powi(4) / 64.0;
    let j_polar = 2.0 * i_bend;
    let ei = e_mod * i_bend;
    let gj = g_mod * j_polar;
    let t_cr = 2.0 * (ei * f_t).sqrt();
    let theta_cr = t_cr * length / gj;
    // Greenhill clamped-clamped zero-tension buckling torque T_G = 2 * 4.49341 * EI / L
    let t_greenhill = 2.0 * 4.4934095 * ei / length;
    let t_cr_cc = (t_cr * t_cr + t_greenhill * t_greenhill).sqrt();
    let theta_cr_cc = t_cr_cc * length / gj;
    let theta_max = 26.0; // rad (~4.14 turns), drives elastic torque well above T_cr,cc
    let t_elastic_max = gj * theta_max / length;

    let mut b = B::new(
        "Tensioned IGA Cosserat rod - Michell helical buckling",
        &format!(
            "A slender 1.0 m circular polymer Cosserat rod (ChElementBeamIGA, cubic B-spline, 40 spans, d = 10 mm, \
             E = 200 MPa, ν = 0.30, EI = {ei:.5} N·m², GJ = {gj:.5} N·m², weightless) is clamped at x = 0 and \
             welded to a rigid end cap at x = 1.0 m guided along the X axis by a Cylindrical-guide Rotary Motor. \
             First, an axial tension F_t = {f_t:.1} N ramps onto the cap (0..0.15 s); then the motor twists the cap \
             smoothly from 0 to {theta_max:.1} rad ({:.2} turns, pre-buckling elastic torque {t_elastic_max:.2} N·m) \
             over 0.2..2.6 s and holds to 3.0 s. A tiny 5 mN mid-span lateral imperfection (< 0.15 % of F_t) breaks \
             axisymmetry while keeping pre-buckling lateral deflection below 0.5 mm. Analytic check (Greenhill 1883; \
             Michell 1890; Thompson & Champneys 1996): the infinite-rod Michell helical buckling threshold is \
             T_cr = 2√(EI·F_t) = {t_cr:.3} N·m (θ_cr = {theta_cr:.2} rad); adding clamped-end flexural stiffening \
             (T_G = 8.987·EI/L = {t_greenhill:.3} N·m) raises finite-length onset to \
             T_cr,cc ≈ √(T_cr² + T_G²) = {t_cr_cc:.3} N·m (θ_cr,cc ≈ {theta_cr_cc:.1} rad). Watch 'MidDeflection | \
             node displacement |u|' stay near zero for T < T_cr and grow sharply into a lateral helical loop with \
             axial shortening of 'TipCap' once T surpasses T_cr,cc.",
            theta_max / (2.0 * PI),
        ),
    );

    let rod = b.add(
        "fe_line",
        "Rod",
        280.0,
        220.0,
        &[
            ("element", ch("IGA beam (Cosserat rod)")),
            ("order", i(3)),
            ("section", ch("Circular")),
            ("wy", n(d)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(e_mod)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("beta", n(5e-3)),
            ("gravity", Value::Bool(false)),
        ],
    );
    let mut rod_asset =
        line_asset(vec![[0.0, 0.0, 0.0], [length, 0.0, 0.0]], vec![near_iface("mid", [0.5 * length, 0.0, 0.0])], 0.025);
    rod_asset.name = "Rod".into();
    b.set_geom(rod, rod_asset);

    let root = b.add("fixed_support", "RootClamp", 80.0, 220.0, &[]);
    let perturb =
        b.add("force", "MidPerturb", 280.0, 80.0, &[("dir", v3(0.0, 0.005, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    let mid_probe = b.add("point_probe", "MidDeflection", 280.0, 360.0, &[]);

    // mass and inertia of a solid 20 g cylinder (radius 16 mm, length 20 mm); the chuck is only drawn
    let (cap_m, cap_r, cap_l) = (0.02, 0.016f64, 0.02f64);
    let across = cap_m * (3.0 * cap_r * cap_r + cap_l * cap_l) / 12.0;
    let tip_cap = b.add(
        "body",
        "TipCap",
        500.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(cap_m)),
            ("inertia", v3(0.5 * cap_m * cap_r * cap_r, across, across)),
            ("pos", v3(length, 0.0, 0.0)),
        ],
    );
    import_step(&mut b, tip_cap, "rod_chuck");

    let tension = b.add(
        "force",
        "AxialTension",
        500.0,
        80.0,
        &[
            ("dir", v3(f_t, 0.0, 0.0)),
            ("point", v3(length, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.15, y1: 1.0 })),
        ],
    );

    let motor = b.add(
        "motor_rot",
        "TwistMotor",
        700.0,
        220.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Cylindrical")),
            ("pos", v3(length, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.2, y0: 0.0, t1: 2.6, y1: theta_max })),
        ],
    );
    let stator = b.add("ground", "StatorFrame", 880.0, 220.0, &[]);

    b.con(root, "to", rod, "end A");
    b.con(perturb, "to", rod, "mid");
    b.con(mid_probe, "at", rod, "mid");
    b.con(rod, "end B", tip_cap, "frame");
    b.con(tension, "to", tip_cap, "frame");
    b.con(motor, "rotor", tip_cap, "frame");
    b.con(motor, "stator", stator, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 3.0;
    s.dt = 2e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    s.integrator = Integrator::Hht;
    s.solver_qr = true;
    b.p
}
