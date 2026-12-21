//! Nodal field loads on a body must add up to the wrench of the lumped force method. For the U-core and
//! armature of an electromagnet (200 turns, 10 A, 2 mm gaps, linear iron mu_r = 5000) the nodal surface loads
//! `nodal_forces_2d` on the armature nodes that a motion link maps onto a finite-element part are compared with
//! the virtual-work wrench `virtual_work_2d`: their sum is the force, and their moment about a point is the torque
//! about that point (the loads are the generalized forces of the virtual displacement field, so a rigid rotation
//! about the point does the same work). A second check ties the force to the gap field: |F_y| = B_g^2 A_g / mu0
//! to 18% (the fringing of 2 mm gaps against 20 mm poles adds area that the closed form leaves out).
//!
//! Tolerances: the two methods evaluate the same expression on the same shell of elements, so the force agrees
//! to 1e-6 of |F| and the torque about a point 0.15 m away to 1e-3 of |T|; the closed-form check uses 18%.

use crate::common::*;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::{ElemShape, MeshParams};
use omp::mag::MU0;
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D, Winding2D};
use omp::mag::force::{nodal_forces_2d, virtual_work_2d};
use omp::mag::materials::{BhCurve, MagMaterial};
use omp::mag::wrench::{map_nodal_conservative, nodal_resultant};

#[test]
fn nodal_loads_on_armature_sum_to_virtual_work_wrench() {
    let g = 0.002;
    let depth = 0.05;
    let a_g = 0.020 * depth;
    let rect = |c: [f64; 2], s: [f64; 2]| Shape::Rect { center: c, size: s, angle: 0.0 };
    let left_leg = rect([-0.020, -0.015], [0.020, 0.030]);
    let right_leg = rect([0.020, -0.015], [0.020, 0.030]);
    let yoke = rect([0.0, -0.040], [0.060, 0.020]);
    let arm = rect([0.0, g + 0.010], [0.060, 0.020]);
    let coil_go = rect([-0.0065, -0.015], [0.007, 0.020]);
    let coil_ret = rect([-0.0335, -0.015], [0.007, 0.020]);
    let air_box = rect([0.0, -0.010], [0.160, 0.140]);

    let air = vec![
        union(air_box),
        subtract(left_leg.clone()),
        subtract(right_leg.clone()),
        subtract(yoke.clone()),
        subtract(arm.clone()),
        subtract(coil_go.clone()),
        subtract(coil_ret.clone()),
    ];
    let regs = vec![
        (0, Region::new(&air).unwrap()),
        (1, Region::new(&[union(left_leg), union(right_leg), union(yoke)]).unwrap()),
        (2, Region::new(&[union(arm)]).unwrap()),
        (3, Region::new(&[union(coil_go)]).unwrap()),
        (4, Region::new(&[union(coil_ret)]).unwrap()),
    ];
    let mesh = mesh_multiregion_2d(
        &regs,
        &MeshParams { shape: ElemShape::Tri6, size: 0.003, min_size: 0.0008, growth: 1.3 },
        None,
    )
    .unwrap();
    let mut fem = Fem2dModel::new(mesh, depth).unwrap();
    let iron = MagMaterial {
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
    fem.set_region(1, RegionProp2D { mat: iron.clone(), ..Default::default() });
    fem.set_region(2, RegionProp2D { mat: iron, ..Default::default() });
    fem.set_region(3, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    fem.set_region(4, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    let bnodes: Vec<u32> = fem
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            (p[0].abs() - 0.080).abs() < 1e-3 || (p[1] + 0.080).abs() < 1e-3 || (p[1] - 0.060).abs() < 1e-3
        })
        .map(|(i, _)| i as u32)
        .collect();
    let nb = bnodes.len();
    fem.add_bc(Bc2D::Dirichlet { nodes: bnodes, values: vec![0.0; nb] });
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

    let pivot = [-0.15, 0.0];
    let vw = virtual_work_2d(&fem, &sol, &[2], pivot).unwrap();
    let loads = nodal_forces_2d(&fem, &sol, &[2]).unwrap();
    let pos: Vec<[f64; 3]> = fem.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect();
    let (sum, moment) = nodal_resultant(&loads, &pos, [pivot[0], pivot[1], 0.0]);

    // The armature is pulled down toward the core: the force is mostly -y.
    assert!(vw.force[1] < -50.0, "armature attraction F_y = {} N", vw.force[1]);
    let f_norm = (vw.force[0].hypot(vw.force[1])).max(1.0);
    for k in 0..2 {
        assert!(
            (sum[k] - vw.force[k]).abs() < 1e-6 * f_norm,
            "nodal force sum[{k}] = {} N vs virtual work {} N",
            sum[k],
            vw.force[k]
        );
    }
    assert!(sum[2].abs() < 1e-9 * f_norm, "planar loads have no z component: {}", sum[2]);
    assert!(
        (moment[2] - vw.torque[2]).abs() < 1e-3 * vw.torque[2].abs(),
        "nodal moment {} N m vs virtual-work torque {} N m",
        moment[2],
        vw.torque[2]
    );
    assert!(vw.torque[2] < 0.0, "downward force right of the pivot gives a negative torque about +z: {}", vw.torque[2]);

    // Ties the force to the field in the gaps: F = B_g^2 A_g / mu0, B_g = mu0 N I / (2 g) for a linear core.
    let b_g = MU0 * 200.0 * 10.0 / (2.0 * g);
    let f_gap = b_g * b_g * a_g / MU0;
    assert!(rel(vw.force[1].abs(), f_gap) < 0.18, "|F_y| = {} N vs B_g^2 A_g / mu0 = {f_gap} N", vw.force[1].abs());

    // Conservative mapping onto a coarse, axially extruded 3D structural node cloud must preserve BOTH
    // total force and total moment about `pivot` (not just force).
    let target_pos = vec![
        [-0.025, 0.004, -0.02],
        [0.025, 0.004, -0.02],
        [-0.025, 0.020, -0.02],
        [0.025, 0.020, -0.02],
        [-0.025, 0.004, 0.02],
        [0.025, 0.004, 0.02],
        [-0.025, 0.020, 0.02],
        [0.025, 0.020, 0.02],
    ];
    let mut map = Vec::new();
    for (idx, p) in pos.iter().enumerate() {
        let mut best_d2 = f64::INFINITY;
        for tp in &target_pos {
            let d2 = (p[0] - tp[0]).powi(2) + (p[1] - tp[1]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        let d_min = best_d2.sqrt();
        let tol2 = (1.05 * d_min + 1e-6).powi(2);
        let cols: Vec<usize> = target_pos
            .iter()
            .enumerate()
            .filter_map(|(j, tp)| ((p[0] - tp[0]).powi(2) + (p[1] - tp[1]).powi(2) <= tol2).then_some(j))
            .collect();
        let w = 1.0 / cols.len() as f64;
        map.push((idx, cols.into_iter().map(|j| (j, w)).collect()));
    }
    let (mapped_f, rem_t) = map_nodal_conservative(&loads, &pos, &map, &target_pos);
    let (msum, mmom) = nodal_resultant(&mapped_f, &target_pos, [pivot[0], pivot[1], 0.0]);
    for k in 0..3 {
        assert!((msum[k] - sum[k]).abs() < 1e-9 * f_norm, "mapped force[{k}] = {} vs {}", msum[k], sum[k]);
        assert!(
            (mmom[k] + rem_t[k] - moment[k]).abs() < 1e-9 * vw.torque[2].abs().max(1.0),
            "mapped moment[{k}] = {} vs {}",
            mmom[k] + rem_t[k],
            moment[k]
        );
    }
    assert!(rem_t.iter().all(|v| v.abs() < 1e-10), "3D structural node cloud needs zero residual couple: {rem_t:?}");
}
