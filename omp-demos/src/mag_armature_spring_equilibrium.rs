#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::MU0;
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

fn reg(id: u32, name: &str, material: &str, sigma: Option<f64>, bh: Option<Vec<[f64; 2]>>, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: bh,
        use_total_potential: None,
    }
}

fn rect(op: BoolOp, cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

/// Electromagnet pulling an armature body held by a spring.
/// Analytic check: the field force on the armature is F_y = -(B_gl^2 + B_gr^2) A_g / (2 mu0) (virtual work, 2 gaps of
/// g = 2 mm, A_g = 20 mm x 50 mm) and the spring of stiffness k balances it at x = F_y / k.
pub fn build() -> Project {
    let mut b = B::new(
        "Electromagnet pulling a spring-mounted armature (2D + 3D mechanics)",
        "A U-core electromagnet (200 turns, 3 A, linear iron μ_r = 5000, two 2 mm air gaps of 20 mm × 50 mm) attracts an armature that is a 3D rigid body on a y-prismatic joint and a 5·10⁴ N/m spring. A translation mag_motion_link (virtual-work force) loads the body with the force of the 2D planar Magnetostatic field, and two field probes read the gap flux density B_g. Analytic check: F_y = −(B_gl² + B_gr²) A_g / (2 μ₀) ≈ −29 N (B_g ≈ 0.19 T before fringing), the spring force balances it, and the static displacement is x = F_y / k ≈ −0.58 mm. The 2D mesh does not follow the body, so the field force stays constant while the armature settles.",
    );

    let g = 0.002;
    let depth = 0.05;
    let linear_iron: Option<Vec<[f64; 2]>> =
        Some(vec![[0.0, 0.0], [100.0, 5000.0 * MU0 * 100.0], [1000.0, 5000.0 * MU0 * 1000.0]]);

    let air_box = rect(BoolOp::Union, 0.0, -0.010, 0.160, 0.140);
    let left_leg = (-0.020, -0.015, 0.020, 0.030);
    let right_leg = (0.020, -0.015, 0.020, 0.030);
    let yoke = (0.0, -0.040, 0.060, 0.020);
    let arm = (0.0, g + 0.010, 0.060, 0.020);
    let coil_go = (-0.0065, -0.015, 0.007, 0.020);
    let coil_ret = (-0.0335, -0.015, 0.007, 0.020);
    let u = |p: (f64, f64, f64, f64)| rect(BoolOp::Union, p.0, p.1, p.2, p.3);
    let s = |p: (f64, f64, f64, f64)| rect(BoolOp::Subtract, p.0, p.1, p.2, p.3);
    let regions = vec![
        reg(
            0,
            "air",
            "Air",
            None,
            None,
            vec![air_box, s(left_leg), s(right_leg), s(yoke), s(arm), s(coil_go), s(coil_ret)],
        ),
        reg(1, "core", "Custom", None, linear_iron.clone(), vec![u(left_leg), u(right_leg), u(yoke)]),
        reg(2, "armature", "Custom", None, linear_iron, vec![u(arm)]),
        reg(3, "coil_go", "Copper", Some(0.0), None, vec![u(coil_go)]),
        reg(4, "coil_ret", "Copper", Some(0.0), None, vec![u(coil_ret)]),
    ];

    let dom = b.add(
        "mag_domain_2d",
        "Magnet",
        260.0,
        170.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(depth)),
            ("elem", ch("Tri3")),
            ("size", n(0.003)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let coil = b.add(
        "mag_winding",
        "Coil",
        60.0,
        170.0,
        &[
            ("region", txt("coil_go")),
            ("return_region", txt("coil_ret")),
            ("type", ch("Stranded")),
            ("turns", i(200)),
            ("i_src", f(FnSpec::Const { v: 3.0 })),
        ],
    );
    let link = b.add(
        "mag_motion_link",
        "ForceLink",
        470.0,
        170.0,
        &[
            ("region", txt("armature")),
            ("air_regions", txt("air")),
            ("motion", ch("Translation")),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("force_method", ch("Virtual work")),
        ],
    );
    let p_l = b.add("mag_field_probe", "GapLeft", 260.0, 330.0, &[("pos", v3(-0.020, 0.5 * g, 0.0)), ("component", ch("By"))]);
    let p_r = b.add("mag_field_probe", "GapRight", 260.0, 410.0, &[("pos", v3(0.020, 0.5 * g, 0.0)), ("component", ch("By"))]);

    let arm = b.add(
        "body",
        "Armature",
        690.0,
        170.0,
        &[("mass", n(0.5)), ("pos", v3(0.0, 0.012, 0.0))],
    );
    b.set_geom(arm, box_asset("Armature", [0.0; 3], [0.06, 0.02, 0.05], [0.0; 3]));
    let guide = b.add("prismatic", "Guide", 690.0, 300.0, &[("pos", v3(0.0, 0.012, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let spring = b.add(
        "tsda",
        "Spring",
        880.0,
        90.0,
        &[
            ("pa", v3(0.0, 0.062, 0.0)),
            ("pb", v3(0.0, 0.012, 0.0)),
            ("k", n(5.0e4)),
            ("c", n(0.0)),
            ("l0", n(0.05)),
        ],
    );
    let frame = b.add("ground", "Frame", 880.0, 300.0, &[]);

    b.con(coil, "domain", dom, "domain");
    b.con(link, "domain", dom, "domain");
    b.con(p_l, "domain", dom, "domain");
    b.con(p_r, "domain", dom, "domain");
    b.con(link, "body", arm, "frame");
    b.con(guide, "A", arm, "frame");
    b.con(guide, "B", frame, "frame");
    b.con(spring, "A", frame, "frame");
    b.con(spring, "B", arm, "frame");

    let st = &mut b.p.study;
    st.kind = StudyKind::Static;
    st.static_nonlinear = true;
    st.gravity = [0.0; 3];
    b.p
}
