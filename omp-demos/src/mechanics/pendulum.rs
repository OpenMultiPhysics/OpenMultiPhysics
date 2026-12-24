use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Simple pendulum",
        "After demo_MBS_pendulum: a rod hinged to the ground at its top end; the hinge is placed 'Relative to A' (half a rod length from the rod's center), so moving the rod moves the hinge with it. Check: the 1 m, 2.5 kg rod (0.05 m square section) has I = m (L^2 + a^2) / 12 + m (L / 2)^2 = 0.834 kg m^2 about the hinge, so the small-angle period is 2 pi sqrt(I / (m g L / 2)) = 1.638 s; the 30 deg release amplitude lengthens it by 1 + theta0^2 / 16 + 11 theta0^4 / 3072 = 1.0174 to 1.667 s (run: successive extremes of the pitch angle, +-30 deg, are 0.834 s apart, period 1.667 s). The rod is drawn as an imported eye rod on a floor stand; its mass and inertia are those of the square section.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let rod = b.add(
        "body",
        "Rod",
        380.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.5)),
            ("inertia", v3(2.5 * 1.0025 / 12.0, 2.5 * 1.0025 / 12.0, 2.5 * 0.005 / 12.0)),
            ("pos", v3(0.0, 0.0, -0.5)),
            ("rot", v3(0.0, 30.0, 0.0)),
        ],
    );
    import_step(&mut b, rod, "eye_rod");
    let hinge = b.add(
        "revolute",
        "Hinge",
        230.0,
        200.0,
        &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, 0.5)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    b.con(hinge, "A", rod, "frame");
    b.con(hinge, "B", gnd, "frame");
    let pp = b.add("point_probe", "TipProbe", 560.0, 120.0, &[("point", v3(0.0, 0.0, -0.5))]);
    b.con(pp, "at", rod, "frame");
    b.add("energy_probe", "Energy", 560.0, 300.0, &[]);
    // under the hinge: half a rod length from the rod centre along its axis, pitched by 30 deg
    let stand = b.add(
        "body",
        "HingeStand",
        80.0,
        160.0,
        &[("fixed", yes()), ("pos", v3(0.25, 0.0, -0.5 + 0.25 * 3.0_f64.sqrt()))],
    );
    b.p.comp_mut(stand).unwrap().material = Some("steel_s355".into());
    import_step(&mut b, stand, "joint_pin_stand_1200");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    b.p
}
