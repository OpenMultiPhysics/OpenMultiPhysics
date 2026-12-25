use crate::prelude::*;

/// Moving-coil voice-coil actuator whose coil shaft and free magnet housing exchange equal-and-opposite
/// axial force (linear momentum and energy conservation).
///
/// Setup: 2 A DC current source drives `el_voice_coil` (R_e = 4 Ohm, L_e = 0, Bl = 10 T*m, housing_axis = +z)
/// coupled to a 0.1 kg coil shaft (`Coil`) and a free 0.5 kg 3D housing body (`Housing`), zero gravity.
/// Analytic checks over t = 0..0.05 s:
/// - Force F = Bl * I = 20 N on the coil (+z) and -20 N on the housing (-z).
/// - Accelerations a_c = +F / m_c = +200 m/s^2, a_h = -F / m_h = -40 m/s^2 -> v_c(0.05) = +10 m/s,
///   v_h(0.05) = -2 m/s, relative speed v_rel = v_c - v_h = +12 m/s.
/// - Linear momentum: m_c * v_c + m_h * v_h = 0 identically; ratio v_h / v_c = -m_c / m_h = -0.2.
/// - Back-EMF e = Bl * v_rel = 120 V at t = 0.05 s.
/// - Energy: E_supply = KE_coil + KE_housing + I^2 * R_e * t = 5.0 + 1.0 + 0.8 = 6.8 J.
pub fn build() -> Project {
    let mut b = B::new(
        "Voice-coil actuator recoil on a free housing (linear momentum & energy)",
        "A 2 A DC current source drives a moving-coil actuator (`el_voice_coil`, R_e = 4 Ω, L_e = 0, \
Bl = 10 T·m) whose 'shaft' interface drives a 0.1 kg moving coil (`Coil`) and whose 'housing' interface \
couples to a free 0.5 kg magnet housing (`Housing`) along the z axis in zero gravity. The Lorentz force \
F = Bl·I = 20 N accelerates the coil at +200 m/s² while the equal-and-opposite reaction −20 N accelerates \
the housing at −40 m/s².\n\n\
Analytic checks at t = 0.05 s: v_coil = +10.0 m/s, v_housing = −2.0 m/s (momentum m_c·v_c + m_h·v_h = 0, \
ratio v_h/v_c = −0.2), back-EMF e = Bl·(v_c − v_h) = 120.0 V, and electrical energy delivered by the \
source (6.80 J) equals coil KE (5.00 J) + housing KE (1.00 J) + copper loss (0.80 J).",
    );

    let isrc = b.add("el_isource", "Drive", 60.0, 140.0, &[("dc", n(2.0))]);
    let gnd = b.add("el_ground", "GND", 60.0, 280.0, &[]);
    let vc = b.add(
        "el_voice_coil",
        "VoiceCoil",
        260.0,
        140.0,
        &[
            ("re", n(4.0)),
            ("le", n(0.0)),
            ("bl", n(10.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let coil = b.add("shaft", "Coil", 480.0, 80.0, &[("inertia", n(0.1)), ("angle0", n(0.0)), ("speed0", n(0.0))]);
    let housing = b.add(
        "body",
        "Housing",
        480.0,
        220.0,
        // inertia of a solid cylinder of 25 mm radius and 40 mm length with 0.5 kg
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.5)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1.44792e-4, 1.44792e-4, 1.5625e-4)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    // Magnet housing: a 50 mm diameter, 40 mm long pot magnet with its annular air gap open towards +z (the coil side)
    import_step(&mut b, housing, "pot_magnet");

    b.con(isrc, "p", vc, "p");
    b.con(vc, "n", gnd, "p");
    b.con(isrc, "n", gnd, "p");
    b.con(vc, "shaft", coil, "shaft");
    b.con(vc, "housing", housing, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.05;
    s.dt = 1.0e-4;
    s.out_dt = 1.0e-4;
    s.gravity = [0.0; 3];
    b.p
}
