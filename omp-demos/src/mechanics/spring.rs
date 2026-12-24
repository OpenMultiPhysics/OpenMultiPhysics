use crate::prelude::*;

/// Top beam of the springs with a guide rod under each, two side posts and a base; the origin is between the anchors.
fn frame_asset() -> GeometryAsset {
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let rod = |x: f64| GeomOp::Cylinder { a: pv3([x, 0.0, -1.56]), b: pv3([x, 0.0, 0.01]), radius: pnum(0.008) };
    cad_union(
        "SpringFrame",
        vec![
            ("Top beam", bx([0.0, 0.0, 0.02], [1.36, 0.08, 0.04])),
            ("Left post", bx([-0.66, 0.0, -0.76], [0.05, 0.06, 1.6])),
            ("Right post", bx([0.66, 0.0, -0.76], [0.05, 0.06, 1.6])),
            ("Base", bx([0.0, 0.0, -1.56], [1.44, 0.24, 0.03])),
            ("Left guide rod", rod(-0.5)),
            ("Right guide rod", rod(0.5)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Spring-dampers",
        "After demo_MBS_spring: two masses hang on spring-dampers on vertical guides, one with a linear law and one with a nonlinear force table F(deflection). Checks: the linear mass (1 kg, k = 50 N/m, c = 0.5 N s/m) oscillates with period 2 pi sqrt(m / k) = 0.889 s (run: 0.889 s) about the static stretch m g / k = 0.196 m, i.e. z = -1.196 m. The table spring balances the weight where F(deflection) = 9.81 N, between the points (0.1 m, 3 N) and (0.5 m, 40 N): a stretch of 0.1 + (9.81 - 3) / 92.5 = 0.174 m, so the nonlinear mass oscillates about z = -1.174 m (run: first extremes -1.314 and -1.033 m, centred on -1.174 m). Both weights are the same imported part, sliding on a guide rod under a fixed frame.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let m1 = b.add(
        "body",
        "LinearMass",
        340.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.001, 0.001, 0.001)),
            ("pos", v3(-0.5, 0.0, -1.0)),
        ],
    );
    let mass_geom = import_step(&mut b, m1, "joint_weight_100");
    let m2 = b.add(
        "body",
        "NonlinearMass",
        640.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.001, 0.001, 0.001)),
            ("pos", v3(0.5, 0.0, -1.0)),
        ],
    );
    b.bind_geom(m2, mass_geom);
    let s1 = b.add(
        "tsda",
        "LinearSpring",
        340.0,
        240.0,
        &[("pa", v3(-0.5, 0.0, 0.0)), ("pb", v3(-0.5, 0.0, -1.0)), ("k", n(50.0)), ("c", n(0.5)), ("l0", n(1.0))],
    );
    let s2 = b.add(
        "tsda",
        "NonlinearSpring",
        640.0,
        240.0,
        &[
            ("pa", v3(0.5, 0.0, 0.0)),
            ("pb", v3(0.5, 0.0, -1.0)),
            ("law", ch("Nonlinear table")),
            ("c", n(0.5)),
            ("l0", n(1.0)),
            (
                "f_defl",
                f(FnSpec::Table { pts: vec![[-0.5, -100.0], [-0.1, -8.0], [0.0, 0.0], [0.1, 3.0], [0.5, 40.0]] }),
            ),
        ],
    );
    let g1 =
        b.add("prismatic", "Guide1", 220.0, 120.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(0.0, 0.0, 1.0))]);
    let g2 =
        b.add("prismatic", "Guide2", 820.0, 120.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(s1, "A", gnd, "frame");
    b.con(s1, "B", m1, "frame");
    b.con(s2, "A", gnd, "frame");
    b.con(s2, "B", m2, "frame");
    b.con(g1, "A", m1, "frame");
    b.con(g1, "B", gnd, "frame");
    b.con(g2, "A", m2, "frame");
    b.con(g2, "B", gnd, "frame");
    let frame = b.add("body", "SpringFrame", 80.0, 160.0, &[("fixed", yes())]);
    b.p.comp_mut(frame).unwrap().material = Some("steel_s355".into());
    b.set_geom(frame, frame_asset());
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
