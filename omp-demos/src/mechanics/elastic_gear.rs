use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new("Elastic gear pair", "A speed motor drives a pinion that meshes with a wheel through ChShaftsElasticGear: compliant teeth (stiffness and damping at the contact point) make the wheel speed oscillate around the ideal speed ratio −rA/rB = −0.5 (the wheel turns against the pinion).");
    let g = b.add("shaft_ground", "Ground", 60.0, 340.0, &[]);
    let m = b.add("motor_speed", "Motor", 160.0, 200.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.2, y1: 20.0 }))]);
    let s1 = b.add("shaft", "Pinion", 300.0, 100.0, &[("inertia", n(0.01))]);
    let eg = b.add(
        "elastic_gear",
        "Mesh",
        460.0,
        200.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Spur")),
            ("internal", Value::Bool(false)),
            ("module_mm", n(5.0)),
            ("teeth_a", i(20)),
            ("teeth_b", i(40)),
            ("pressure_angle_deg", n(20.0)),
            ("face_width_mm", n(25.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.0)),
            ("stiffness_mode", ch("Manual")),
            ("k", n(1e5)),
            ("c", n(10.0)),
            ("time_varying_mesh", Value::Bool(false)),
            ("tip_relief_um", n(15.0)),
            ("tip_relief_b_um", n(15.0)),
            ("lead_crowning_um", n(10.0)),
            ("edge_chamfer_mm", n(0.3)),
        ],
    );
    let s2 = b.add("shaft", "Wheel", 620.0, 100.0, &[("inertia", n(0.05))]);
    b.con(m, "out", s1, "shaft");
    b.con(m, "stator", g, "shaft");
    b.con(eg, "A", s1, "shaft");
    b.con(eg, "B", s2, "shaft");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    s.gravity = [0.0; 3];
    b.p
}
