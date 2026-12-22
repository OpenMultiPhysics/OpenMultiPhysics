//! Air-gap electromagnetic attraction force via virtual work and Maxwell Stress Tensor (MST):
//! For a high-permeability U-core facing a movable rectangular armature across two equal air gaps
//! of area A_g = w_p * depth and length g << w_p, neglecting fringing:
//!   F_y = -2 * (B_g^2 * A_g) / (2 * μ_0) = -B_g^2 * A_g / μ_0.
//! Verified by:
//!   1. Full `mag_domain_2d` + `mag_winding` + `mag_motion_link` (Virtual work) + `mag_field_probe`
//!      in the air gap, checking virtual-work force against F_analytic = B_g^2 * A_g / μ_0.
//!   2. Direct `Fem2dModel` cross-check comparing `virtual_work_2d` and `mst_polyline_2d` around
//!      the armature through the air-gap center plane (< 2% agreement).

use crate::common::*;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::{ElemShape, MeshParams};
use omp::mag::MU0;
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D, Winding2D};
use omp::mag::force::{mst_polyline_2d, virtual_work_2d};
use omp::mag::link::MagInlineRegion;
use omp::mag::materials::{BhCurve, MagMaterial};

#[test]
fn maxwell_stress_and_virtual_work_airgap_force() {
    // Geometry (in meters):
    // U-core legs: x in [-0.030, -0.010] and [0.010, 0.030], y in [-0.030, 0.0]
    // U-core yoke: x in [-0.030, 0.030], y in [-0.050, -0.030]
    // Left coil window: x in [-0.010, -0.002], y in [-0.026, -0.004] (+N*I)
    // Right coil window: x in [0.002, 0.010], y in [-0.026, -0.004] (-N*I) -> encircles left leg?
    // Simpler symmetric excitation: coil around yoke or two coils in opposite polarity on left & right legs:
    // Left leg outer x in [-0.036, -0.030], inner [-0.010, -0.004]; or center-yoke excitation:
    // Single-gap C-core or symmetric plunger:
    // Let's place left leg x in [-0.030, -0.010], y in [-0.030, 0.0], right leg [0.010, 0.030], y in [-0.030, 0.0],
    // yoke [-0.030, 0.030] x [-0.050, -0.030],
    // coil around left leg: go at [-0.010, -0.003]x[-0.025,-0.005], return at [-0.037, -0.030]x[-0.025,-0.005].
    // Armature: x in [-0.030, 0.030], y in [g, g + 0.020] with g = 0.002 m.
    let g = 0.002;
    let depth = 0.05;
    let w_p = 0.020;
    let a_g = w_p * depth;

    let left_leg = Shape::Rect { center: [-0.020, -0.015], size: [0.020, 0.030], angle: 0.0 };
    let right_leg = Shape::Rect { center: [0.020, -0.015], size: [0.020, 0.030], angle: 0.0 };
    let yoke = Shape::Rect { center: [0.0, -0.040], size: [0.060, 0.020], angle: 0.0 };
    let arm = Shape::Rect { center: [0.0, g + 0.010], size: [0.060, 0.020], angle: 0.0 };
    let coil_go = Shape::Rect { center: [-0.0065, -0.015], size: [0.007, 0.020], angle: 0.0 };
    let coil_ret = Shape::Rect { center: [-0.0335, -0.015], size: [0.007, 0.020], angle: 0.0 };
    let air_box = Shape::Rect { center: [0.0, -0.010], size: [0.160, 0.140], angle: 0.0 };

    // Linear high-permeability core (mu_r = 5000) for clean analytic comparison
    let linear_iron = Some(vec![[0.0, 0.0], [100.0, 5000.0 * MU0 * 100.0], [1000.0, 5000.0 * MU0 * 1000.0]]);

    let regions = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: vec![
                union(air_box.clone()),
                subtract(left_leg.clone()),
                subtract(right_leg.clone()),
                subtract(yoke.clone()),
                subtract(arm.clone()),
                subtract(coil_go.clone()),
                subtract(coil_ret.clone()),
            ],
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(1),
            name: "core".into(),
            material: "Custom".into(),
            features: vec![union(left_leg.clone()), union(right_leg.clone()), union(yoke.clone())],
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: linear_iron.clone(),
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(2),
            name: "armature".into(),
            material: "Custom".into(),
            features: vec![union(arm.clone())],
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: linear_iron.clone(),
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(3),
            name: "coil_go".into(),
            material: "Copper".into(),
            features: vec![union(coil_go.clone())],
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(4),
            name: "coil_ret".into(),
            material: "Copper".into(),
            features: vec![union(coil_ret.clone())],
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];

    let mut b = B::new("c_core_force", "");
    let dom = b.add(
        "mag_domain_2d",
        "Dom",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(depth)),
            ("elem", ch("Tri6")),
            ("size", n(0.0025)),
            ("air_bc", ch("Dirichlet A=0")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w = b.add(
        "mag_winding",
        "Coil",
        400.0,
        50.0,
        &[
            ("region", Value::Text("coil_go".into())),
            ("return_region", Value::Text("coil_ret".into())),
            ("type", ch("Stranded")),
            ("turns", i(200)),
            ("i_src", f(FnSpec::Const { v: 10.0 })),
        ],
    );
    let mot = b.add(
        "mag_motion_link",
        "ForceLink",
        400.0,
        120.0,
        &[
            ("region", Value::Text("armature".into())),
            ("air_regions", Value::Text("air".into())),
            ("motion", ch("Translation")),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("force_method", ch("Virtual work")),
        ],
    );
    let p_l = b.add(
        "mag_field_probe",
        "GapLeft",
        400.0,
        190.0,
        &[("pos", v3(-0.020, 0.5 * g, 0.0)), ("component", ch("By"))],
    );
    let p_r = b.add(
        "mag_field_probe",
        "GapRight",
        400.0,
        240.0,
        &[("pos", v3(0.020, 0.5 * g, 0.0)), ("component", ch("By"))],
    );
    b.con(w, "domain", dom, "domain");
    b.con(mot, "domain", dom, "domain");
    b.con(p_l, "domain", dom, "domain");
    b.con(p_r, "domain", dom, "domain");
    let mut proj = b.p;
    proj.study.kind = StudyKind::Static;
    let res = run(&proj, 0);

    let fy_vw = last(&res, "ForceLink", "force y");
    let bl = last(&res, "GapLeft", "By");
    let br = last(&res, "GapRight", "By");
    let f_analytic = -(bl * bl + br * br) * a_g / (2.0 * MU0);
    // Fringing increases effective gap area slightly (~5-12% at g/w = 0.1) and the two point probes sample the
    // gap field only at x = +-20 mm, so the zero-fringing estimate is checked to 10% (observed -6.1 %).
    crate::common::measure("vw_vs_probe_b2a", fy_vw, f_analytic);
    assert!(fy_vw < 0.0, "Armature must be attracted downward toward core: Fy = {fy_vw}");
    assert!(
        rel(fy_vw, f_analytic) < 0.10,
        "Virtual-work Fy={fy_vw:.3} N vs zero-fringing B^2 A / mu0 = {f_analytic:.3} N (Bl={bl:.3}, Br={br:.3})"
    );

    // 2. Direct MST vs Virtual-Work cross-consistency check on the same Fem2dModel
    let regs = vec![
        (0, Region::new(&regions[0].features).unwrap()),
        (1, Region::new(&regions[1].features).unwrap()),
        (2, Region::new(&regions[2].features).unwrap()),
        (3, Region::new(&regions[3].features).unwrap()),
        (4, Region::new(&regions[4].features).unwrap()),
    ];
    let mesh = mesh_multiregion_2d(
        &regs,
        &MeshParams { shape: ElemShape::Tri6, size: 0.002, min_size: 0.0005, growth: 1.3 },
        None,
    )
    .unwrap();
    let mut fem = Fem2dModel::new(mesh, depth).unwrap();
    let iron_mat = MagMaterial {
        name: "Iron".into(),
        bh: BhCurve::linear(5000.0),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };
    fem.set_region(0, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    fem.set_region(1, RegionProp2D { mat: iron_mat.clone(), ..Default::default() });
    fem.set_region(2, RegionProp2D { mat: iron_mat, ..Default::default() });
    fem.set_region(3, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    fem.set_region(4, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    let mut bnodes = Vec::new();
    for (ni, p) in fem.nodes.iter().enumerate() {
        if (p[0].abs() - 0.080).abs() < 1e-3 || (p[1] + 0.080).abs() < 1e-3 || (p[1] - 0.060).abs() < 1e-3 {
            bnodes.push(ni as u32);
        }
    }
    let bn_len = bnodes.len();
    fem.add_bc(Bc2D::Dirichlet { nodes: bnodes, values: vec![0.0; bn_len] });
    fem.add_winding(Winding2D {
        name: "Coil".into(),
        arms: vec![(3, 1.0), (4, -1.0)],
        turns: 200.0,
        solid: false,
        sigma: 0.0,
        r_dc: 0.0,
        r_end: 0.0,
        l_end: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        temp_c: 25.0,
    });
    fem.prepare().unwrap();
    let sol = fem.solve_static(&[10.0]).unwrap();
    let f_vw = virtual_work_2d(&fem, &sol, &[2], [0.0, 0.0]).unwrap();
    // CCW contour enclosing armature through mid-gap y = 0.5*g
    let contour = [[-0.045, 0.5 * g], [0.045, 0.5 * g], [0.045, g + 0.032], [-0.045, g + 0.032]];
    let f_mst = mst_polyline_2d(&fem, &sol, &contour, [0.0, 0.0], true, 16).unwrap();
    assert!(
        f_mst.force[1] < 0.0 && f_vw.force[1] < 0.0,
        "Both MST ({:.3} N) and Virtual Work ({:.3} N) forces must be attractive (negative y)",
        f_mst.force[1],
        f_vw.force[1]
    );
    assert!(
        rel(f_mst.force[1], f_vw.force[1]) < 0.02,
        "MST Fy={:.3} N vs Virtual Work Fy={:.3} N",
        f_mst.force[1],
        f_vw.force[1]
    );
}
