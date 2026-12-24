//! Clamped-free IGA Cosserat rod twisted at the free end: exact Saint-Venant torsion verification.
use crate::prelude::*;
use std::f64::consts::PI;

/// Straight circular IGA Cosserat rod (`ChElementBeamIGA`, cubic B-spline) clamped at `x = 0` and
/// twisted quasi-statically at `x = L = 1.0 m` by an angle-controlled `motor_rot` (`guide = Cylindrical`).
///
/// Analytic check (Saint-Venant torsion of a circular shaft):
/// - `d = 0.010 m`, `J = pi * d^4 / 32 = 9.8175e-10 m^4`
/// - `E = 200 GPa`, `nu = 0.30` -> `G = E / (2*(1 + nu)) = 76.923 GPa`
/// - Torsional stiffness `k_t = G * J / L = 75.519 N*m/rad`
/// - Commanded twist `theta = 0.50 rad` (`28.65 deg`) -> exact steady torque
///   `T = G * J * theta / L = 37.760 N*m` (max surface shear stress `tau_max = 192.3 MPa`).
pub fn build() -> Project {
    let length = 1.0;
    let d: f64 = 0.010;
    let e_mod = 2.0e11;
    let nu = 0.30;
    let rho = 7800.0;
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let j_polar = PI * d.powi(4) / 32.0;
    let kt = g_mod * j_polar / length;
    let theta_end = 0.50; // rad (28.65 deg)
    let t_exact = kt * theta_end;
    let tau_max_mpa = g_mod * (0.5 * d) * theta_end / length * 1e-6;

    let mut b = B::new(
        "IGA Cosserat rod - Saint-Venant torsion",
        &format!(
            "A 1.0 m circular steel Cosserat rod (ChElementBeamIGA, cubic B-spline, 10 spans, d = 10 mm, \
             E = 200 GPa, ν = 0.30, G = E/[2(1+ν)] = 76.923 GPa, J = πd⁴/32 = 9.817×10⁻¹⁰ m⁴, weightless) \
             is clamped at x = 0 and welded to a light rigid end cap at x = 1.0 m. A Rotary Motor in Angle \
             mode with a Cylindrical guide (leaving axial motion free) twists the tip smoothly from 0 to \
             θ = {theta_end:.2} rad ({:.2}°) over 0.8 s and holds until 1.2 s. Analytic check (Saint-Venant \
             torsion): torsional stiffness G·J/L = {kt:.3} N·m/rad gives exact steady torque \
             T = G·J·θ/L = {t_exact:.3} N·m (maximum surface shear stress τ_max = G·r·θ/L = {tau_max_mpa:.1} MPa). \
             Verify agreement across 'TwistMotor | torque' (+{t_exact:.2} N·m), 'RootClamp | reaction Mx' \
             (−{t_exact:.2} N·m), and 'Rod | section torque T (peak)' ({t_exact:.2} N·m).",
            theta_end.to_degrees(),
        ),
    );

    let rod = b.add(
        "fe_line",
        "Rod",
        260.0,
        200.0,
        &[
            ("element", ch("IGA beam (Cosserat rod)")),
            ("order", i(3)),
            ("section", ch("Circular")),
            ("wy", n(d)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(e_mod)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("beta", n(2e-3)),
            ("gravity", Value::Bool(false)),
        ],
    );
    let mut rod_asset =
        line_asset(vec![[0.0, 0.0, 0.0], [length, 0.0, 0.0]], vec![near_iface("mid", [0.5 * length, 0.0, 0.0])], 0.1);
    rod_asset.name = "Rod".into();
    b.set_geom(rod, rod_asset);

    let root = b.add("fixed_support", "RootClamp", 80.0, 200.0, &[]);
    // mass and inertia of a solid 50 g cylinder (radius 18 mm, length 20 mm); the chuck is only drawn
    let (cap_m, cap_r, cap_l) = (0.05, 0.018f64, 0.02f64);
    let across = cap_m * (3.0 * cap_r * cap_r + cap_l * cap_l) / 12.0;
    let tip_cap = b.add(
        "body",
        "TipCap",
        460.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(cap_m)),
            ("inertia", v3(0.5 * cap_m * cap_r * cap_r, across, across)),
            ("pos", v3(length, 0.0, 0.0)),
        ],
    );
    import_step(&mut b, tip_cap, "rod_chuck");

    let motor = b.add(
        "motor_rot",
        "TwistMotor",
        660.0,
        200.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Cylindrical")),
            ("pos", v3(length, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.8, y1: theta_end })),
        ],
    );
    let stator = b.add("ground", "StatorFrame", 840.0, 200.0, &[]);

    b.con(root, "to", rod, "end A");
    b.con(rod, "end B", tip_cap, "frame");
    b.con(motor, "rotor", tip_cap, "frame");
    b.con(motor, "stator", stator, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.2;
    s.dt = 2e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    s.integrator = Integrator::Hht;
    s.solver_qr = true;
    b.p
}
