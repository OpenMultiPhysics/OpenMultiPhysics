#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Solenoid whose plunger shaft and free housing body exchange equal and opposite force.
/// Parameters: 24 V step on R = 4 Ohm, N = 400 turns, A_g = 2 cm^2, g(x) = 0.5 mm + x, plunger inertia (mass) 0.05 kg
/// starting at x = 4.5 mm, housing body 0.2 kg free in space, no gravity.
/// Analytic check: the electromagnetic force F acts on the plunger and -F on the housing, so m v_p + M v_h = 0 and
/// v_h / v_p = -m / M = -0.25; the relative plunger speed the solenoid reports is v_p - v_h = (1 + m / M) v_p.
pub fn build() -> Project {
    let mut b = B::new(
        "Solenoid plunger recoil on a free housing (circuit + shaft + 3D body)",
        "A 24 V step energizes a 400-turn solenoid (R = 4 Ω, A_g = 2 cm², gap g = 0.5 mm + x) whose 'shaft' interface moves a 0.05 kg plunger shaft starting 4.5 mm from the closed position, and whose 'housing' interface is wired to a free 0.2 kg 3D body. The solenoid applies F on the plunger and −F on the housing along the z axis, so the momentum m v_p + M v_h stays 0 from rest, the speeds are in the ratio v_h / v_p = −m / M = −0.25, and the position and velocity the solenoid reports are relative to the housing (v_rel = (1 + m / M) v_p). The impulse ∫F dt equals m v_p. With the housing interface open, the reaction would go to ground and the housing would not move.",
    );

    let sup = b.add(
        "el_vsource",
        "Supply",
        60.0,
        120.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-3, y1: 24.0 }))],
    );
    let gnd = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let sol = b.add(
        "el_solenoid",
        "Solenoid",
        260.0,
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
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let plunger = b.add("shaft", "Plunger", 480.0, 60.0, &[("inertia", n(0.05)), ("angle0", n(4.5e-3)), ("speed0", n(0.0))]);
    let housing = b.add("body", "Housing", 480.0, 220.0, &[("mass_mode", ch("Point mass")), ("mass", n(0.2)), ("pos", v3(0.0, 0.0, 0.0))]);

    b.con(sup, "p", sol, "p");
    b.con(sol, "n", gnd, "p");
    b.con(sup, "n", gnd, "p");
    b.con(sol, "shaft", plunger, "shaft");
    b.con(sol, "housing", housing, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.0025;
    s.dt = 2.0e-5;
    s.out_dt = 2.0e-5;
    s.gravity = [0.0; 3];
    b.p
}
