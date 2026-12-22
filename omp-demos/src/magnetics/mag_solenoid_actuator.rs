use crate::prelude::*;

/// Electromechanical solenoid actuator pulling a spring-loaded 3D Chrono plunger against a stop.
/// Analytic check: 24 V step on R = 4 Ohm gives steady current I = 6 A (MMF = 2400 A*turns).
/// At initial open stroke x_0 = 4.5 mm (gap g = g_0 + x_0 = 5.0 mm, A_g = 2e-4 m^2, N = 400),
/// unsaturated inductance is L(5 mm) = mu_0*N^2*A_g/g + L_leak = 9.04 mH and initial pull-in
/// force is F_em ~ mu_0*(N*I)^2*A_g/(2*g^2) ~ 29 N (against zero initial spring force).
/// At the closed stop x = 0 (g = g_0 = 0.5 mm), M19 core saturation (B_c ~ 1.75 T) limits the
/// holding force to B_g^2*A_g/(2*mu_0) ~ 220 N, easily overcoming the 1.8 N return spring.
pub fn build() -> Project {
    let mut b = B::new(
        "Solenoid actuator - plunger pull-in and 3D guide",
        "Electro-mechanical DC solenoid actuator (0D+3D Transient study, 0.06 s): a 24 V step energizes a 400-turn M19 steel solenoid (R = 4 Ω, g₀ = 0.5 mm, A_g = 2 cm², l_c = 0.10 m) coupled via a translational Shaft to a 50 g 3D Chrono plunger guided on a Z-axis prismatic joint with stroke limits [0, 6 mm] and a 400 N/m return spring (rest at 4.5 mm). Analytic check: steady current I = 6 A (2400 A·turns); at the open 5.0 mm air gap, L ≈ 9.04 mH and pull-in force F_em ≈ ½ i² dL/dx ≈ 29 N accelerates the plunger to the closed stop (x = 0, g = 0.5 mm) in ~5–10 ms, where M19 saturation (B_c ≈ 1.75 T, B_g ≈ 1.66 T) produces ≈ 220 N holding force against the 1.8 N compressed spring. The magnet frame is fixed: the Solenoid housing is wired to the Housing ground, so the reaction of the pull goes into the frame.",
    );

    let sup = b.add(
        "el_vsource",
        "Supply",
        60.0,
        120.0,
        &[
            ("wave", ch("Function")),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-3, y1: 24.0 })),
        ],
    );
    let gnd_el = b.add("el_ground", "GND", 60.0, 240.0, &[]);

    let sol = b.add(
        "el_solenoid",
        "Solenoid",
        240.0,
        120.0,
        &[
            ("mag_mode", ch("Analytic reluctance")),
            ("material", ch("M19 Silicon Steel")),
            ("n_turns", n(400.0)),
            ("a_c", n(2.0e-4)),
            ("l_c", n(0.10)),
            ("k_stack", n(0.95)),
            ("a_g", n(2.0e-4)),
            ("g0", n(0.5e-3)),
            ("g_min", n(5.0e-5)),
            ("gap_sign", n(1.0)),
            ("r_leak", n(0.0)),
            ("l_leak", n(1.0e-3)),
            ("r", n(4.0)),
            ("x0", n(4.5e-3)),
            ("w0", n(0.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );

    let axis_dof = b.add(
        "shaft",
        "PlungerAxis",
        400.0,
        240.0,
        &[("inertia", n(1.0e-4)), ("angle0", n(4.5e-3)), ("speed0", n(0.0))],
    );
    let link = b.add(
        "shaft_body_trans",
        "DriveLink",
        560.0,
        240.0,
        &[("axis", v3(0.0, 0.0, 1.0)), ("pos", v3(0.0, 0.0, 0.0))],
    );

    let frame = b.add("ground", "Housing", 560.0, 460.0, &[]);
    let plunger = b.add(
        "body",
        "Plunger",
        740.0,
        320.0,
        &[("mass", n(0.05)), ("pos", v3(0.0, 0.0, 4.5e-3))],
    );
    b.set_geom(plunger, cyl_asset("Plunger", [0.0, 0.0, -0.02], [0.0, 0.0, 0.02], 0.008));

    let guide = b.add(
        "prismatic",
        "Guide",
        740.0,
        460.0,
        &[
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("limits", yes()),
            ("lim_min", n(-4.5e-3)),
            ("lim_max", n(1.5e-3)),
        ],
    );
    let spring = b.add(
        "tsda",
        "ReturnSpring",
        560.0,
        340.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, 4.5e-3)),
            ("k", n(400.0)),
            ("c", n(3.0)),
            ("l0", n(4.5e-3)),
        ],
    );

    b.con(sup, "p", sol, "p");
    b.con(sol, "n", gnd_el, "p");
    b.con(sup, "n", gnd_el, "p");

    b.con(sol, "shaft", axis_dof, "shaft");
    b.con(sol, "housing", frame, "frame");
    b.con(axis_dof, "shaft", link, "shaft");
    b.con(link, "body", plunger, "frame");
    b.con(guide, "A", plunger, "frame");
    b.con(guide, "B", frame, "frame");
    b.con(spring, "A", frame, "frame");
    b.con(spring, "B", plunger, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.06;
    s.dt = 2.5e-5;
    s.out_dt = 2.0e-4;
    s.gravity = [0.0; 3];
    b.p
}
