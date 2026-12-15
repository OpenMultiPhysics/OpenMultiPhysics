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

/// Electromagnet whose field torque acts between a rotor and a free housing.
/// Analytic check: the field acts with a torque T on the rotor (`body`) and with -T on the housing
/// (`stator_body`), so the angular momentum about the pivot axis stays zero from rest:
/// J_r*w_r + J_s*w_s = 0, i.e. w_s / w_r = -J_r / J_s = -0.25 for J_r = 1 and J_s = 4 kg*m^2,
/// while the rotor itself speeds up at w_r = T*t / J_r.
pub fn build() -> Project {
    let mut b = B::new(
        "Electromagnet torque between a rotor and a free housing (2D + 3D mechanics)",
        "A U-core electromagnet (200 turns, 10 A) pulls an armature with ~2e2 N across two 2 mm air gaps. The 2D planar Magnetostatic \
         domain is coupled through a rotation mag_motion_link (virtual-work force and torque about a pivot 0.15 m to the left of the \
         armature) to a 3D rotor body (J_r = 1 kg m²) on its 'body' interface and to a housing body (J_s = 4 kg m²) on its 'stator_body' \
         interface. The housing is not attached to ground, only to the rotor through a revolute joint on the pivot axis, so both bodies \
         can turn. Newton's third law for the field torque gives T on the rotor and -T on the housing: the total angular momentum \
         J_r w_r + J_s w_s stays 0 from rest (Transient study, 0.05 s, no gravity), the speed ratio is w_s / w_r = -J_r / J_s = -0.25 and \
         the rotor speed grows as w_r = T t / J_r. With the 'stator_body' interface left open the housing would receive nothing and the \
         reaction would go to ground: the model check warns about that.",
    );

    let g = 0.002;
    let depth = 0.05;
    let x0 = -0.15;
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
            ("i_src", f(FnSpec::Const { v: 10.0 })),
        ],
    );
    let link = b.add(
        "mag_motion_link",
        "TorqueLink",
        470.0,
        170.0,
        &[
            ("region", txt("armature")),
            ("air_regions", txt("air")),
            ("motion", ch("Rotation")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(x0, 0.0, 0.0)),
            ("force_method", ch("Virtual work")),
        ],
    );

    let rotor = b.add(
        "body",
        "Rotor",
        690.0,
        90.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.5, 0.5, 1.0)),
            ("pos", v3(x0, 0.0, 0.0)),
        ],
    );
    b.set_geom(rotor, box_asset("Rotor", [0.0; 3], [0.10, 0.02, 0.02], [0.0; 3]));
    let housing = b.add(
        "body",
        "Housing",
        690.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(5.0)),
            ("inertia", v3(2.0, 2.0, 4.0)),
            ("pos", v3(x0, 0.0, 0.0)),
        ],
    );
    b.set_geom(housing, box_asset("Housing", [0.0; 3], [0.16, 0.06, 0.03], [0.0; 3]));
    let pivot = b.add(
        "revolute",
        "Pivot",
        880.0,
        170.0,
        &[("pos", v3(x0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );

    b.con(coil, "domain", dom, "domain");
    b.con(link, "domain", dom, "domain");
    b.con(link, "body", rotor, "frame");
    b.con(link, "stator_body", housing, "frame");
    b.con(pivot, "A", rotor, "frame");
    b.con(pivot, "B", housing, "frame");

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.t_end = 0.05;
    st.dt = 2.5e-3;
    st.out_dt = 2.5e-3;
    st.gravity = [0.0; 3];
    b.p
}
