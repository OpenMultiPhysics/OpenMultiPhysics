use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Double pendulum",
        "Two rigid links in a vertical plane, hinged with revolute joints, released from a horizontal position — a chaotic system. The shoulder and the elbow are placed relative to Link1. Each link is drawn as a tongue-and-fork link (an imported STEP part) with the mass and inertia of a 0.5 x 0.04 x 0.04 m aluminium bar (2.16 kg); the shoulder pin sits on a floor stand behind the plane of motion.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let l1 = b.add(
        "body",
        "Link1",
        340.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.16)),
            ("inertia", v3(5.76e-4, 0.045288, 0.045288)),
            ("pos", v3(0.25, 0.0, 0.0)),
        ],
    );
    let link_geom = import_step(&mut b, l1, "joint_fork_link_500");
    let l2 = b.add(
        "body",
        "Link2",
        620.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.16)),
            ("inertia", v3(5.76e-4, 0.045288, 0.045288)),
            ("pos", v3(0.75, 0.0, 0.0)),
        ],
    );
    b.bind_geom(l2, link_geom);
    let r1 = b.add(
        "revolute",
        "Shoulder",
        200.0,
        200.0,
        &[("loc_mode", ch("Relative to A")), ("offset", v3(-0.25, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    let r2 = b.add(
        "revolute",
        "Elbow",
        480.0,
        200.0,
        &[("loc_mode", ch("Relative to B")), ("offset", v3(0.25, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    b.con(r1, "A", l1, "frame");
    b.con(r1, "B", gnd, "frame");
    b.con(r2, "A", l2, "frame");
    b.con(r2, "B", l1, "frame");
    let stand = b.add("body", "ShoulderStand", 80.0, 160.0, &[("fixed", yes())]);
    b.p.comp_mut(stand).unwrap().material = Some("steel_s355".into());
    import_step(&mut b, stand, "joint_pin_stand_1200");
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    b.p
}
