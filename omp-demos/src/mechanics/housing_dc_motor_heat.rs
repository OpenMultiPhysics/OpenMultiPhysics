use crate::prelude::*;

/// A permanent-magnet DC motor on a free housing with its winding wired to a thermal node.
/// Angular momentum about the shaft axis: J_f·ω_f + J_b·ω_b = 0. Energy: ∫V·i dt = ½J_f·ω_f² + ½J_b·ω_b² + ∫R_a·i² dt.
/// Heat: the copper loss R_a·i² enters the node, ∫P_cu dt = C·ΔT + ∫(T − T_amb)/R_th dt.
pub fn build() -> Project {
    let mut b = B::new(
        "DC motor on a free housing with winding heat",
        "A 12 V permanent-magnet DC motor (R_a = 1 Ω, L_a = 1 mH, k = 0.05 N·m/A, constant winding resistance) spins a 0.002 kg·m² flywheel; its housing interface sits on a free 2 kg body of 0.1 kg·m² about the shaft axis (no gravity, no joints), so the motor torque reacts on that body instead of the ground. The heat interface of the winding is wired to a 5 J/K thermal mass that leaks through 2 K/W into a 25 °C ambient. \
Check: the flywheel approaches the no-load speed V/k = 240 rad/s (230.2 rad/s after 3 s) while the frame turns the other way, J_f·ω_f + J_b·ω_b = 0 at every instant (frame −4.60 rad/s at 3 s). The supply delivers 110.6 J = ½J_f·ω_f² (53.0 J) + ½J_b·ω_b² (1.06 J) + the copper loss ∫R_a·i² dt (56.0 J). The copper loss is the heat that enters the winding node: 56.0 J = C·ΔT (43.6 J, the node warms by 8.7 K) + the heat passed to the ambient through 2 K/W (12.9 J).",
    );
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let bat = b.add("el_vsource", "Battery", 60.0, 120.0, &[("dc", n(12.0))]);
    let m = b.add(
        "el_dc_motor",
        "Motor",
        300.0,
        120.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(1.0)),
            ("la", n(1e-3)),
            ("k", n(0.05)),
            ("alpha_r", n(0.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let sh = b.add("shaft", "Flywheel", 520.0, 120.0, &[("inertia", n(0.002))]);
    let fr = b.add(
        "body",
        "Frame",
        300.0,
        0.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(2.0)), ("inertia", v3(0.1, 0.1, 0.1))],
    );
    import_step(&mut b, fr, "dc_motor_frame");
    let wind = b.add("th_mass", "Winding", 300.0, 280.0, &[("c", n(5.0)), ("T0", n(298.15))]);
    let rth = b.add("th_conduction", "Rth", 480.0, 280.0, &[("mode", ch("Thermal resistance")), ("r", n(2.0))]);
    let amb = b.add("th_temperature", "Ambient", 640.0, 280.0, &[("T", fc(298.15))]);
    b.con(bat, "p", m, "p");
    b.con(m, "n", g, "p");
    b.con(bat, "n", g, "p");
    b.con(m, "shaft", sh, "shaft");
    b.con(m, "housing", fr, "frame");
    b.con(m, "heat", wind, "node");
    b.con(wind, "node", rth, "a");
    b.con(rth, "b", amb, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
