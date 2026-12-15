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

/// Electromagnet torque between a rotor shaft and a free stator shaft.
/// Analytic check: the field torque T acts on the rotor shaft (`shaft`) and -T on the stator shaft
/// (`stator_shaft`), so J_r*w_r + J_s*w_s stays 0 from rest and w_s / w_r = -J_r / J_s = -0.25
/// for J_r = 1 and J_s = 4 kg*m^2; the rotor angle follows theta_r = T t^2 / (2 J_r).
pub fn build() -> Project {
    let mut b = B::new(
        "Electromagnet torque between a rotor shaft and a free stator shaft (2D + 1D shafts)",
        "The U-core electromagnet of the free-housing example (200 turns, 10 A, 2 mm air gaps, armature force ~3e2 N) acts through a \
         rotation mag_motion_link with virtual-work torque about a pivot 0.15 m to the left of the armature on two free Chrono shafts: \
         the rotor shaft (J_r = 1 kg m²) on the 'shaft' interface and the stator shaft (J_s = 4 kg m²) on the 'stator_shaft' interface. \
         Neither shaft is attached to ground, so the field torque T on the rotor and -T on the stator conserve the total angular momentum: \
         J_r w_r + J_s w_s = 0 from rest (Transient study, 0.05 s in 100 steps of 0.5 ms), the speed ratio is w_s / w_r = -J_r / J_s = -0.25 and the rotor \
         angle is T t² / (2 J_r) (the implicit angle update of the shaft overshoots it by dt / t = 1 % at the end).",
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

    let rotor = b.add("shaft", "RotorShaft", 690.0, 90.0, &[("inertia", n(1.0)), ("angle0", n(0.0)), ("speed0", n(0.0))]);
    let stator = b.add("shaft", "StatorShaft", 690.0, 260.0, &[("inertia", n(4.0)), ("angle0", n(0.0)), ("speed0", n(0.0))]);

    b.con(coil, "domain", dom, "domain");
    b.con(link, "domain", dom, "domain");
    b.con(link, "shaft", rotor, "shaft");
    b.con(link, "stator_shaft", stator, "shaft");

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.t_end = 0.05;
    st.dt = 5.0e-4;
    st.out_dt = 5.0e-4;
    st.gravity = [0.0; 3];
    b.p
}
