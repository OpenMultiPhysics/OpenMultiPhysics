//! Air-gap flux density of a 6-pole surface-magnet rotor (2D planar `Fem2dModel`) against the closed-form radial
//! magnetic circuit of a full magnet ring.
//!
//! Geometry (the 6-pole motor of a public electric-motor-noise tutorial): stator bore radius 32 mm, air gap 1 mm,
//! rotor radius 31 mm, magnet 10 mm thick on a rotor core of radius 21 mm, N40-type magnet B_r = 1.28 T,
//! mu_rec = 1.05, iron mu_r = 1500, six alternating poles of 78 % arc coverage, magnetised radially. The
//! pole pieces are arc segments (annular sectors, 12 chords per arc) drawn 1 mm thinner than the ring (9 mm,
//! 21.5 .. 30.5 mm), so the air path is 0.5 mm at the rotor core and 1.5 mm at the stator bore; straight-sided
//! blocks of that width would reach into the stator bore at their corners.
//!
//! Reference: for a full radially magnetised ring (flux per unit length psi = B(r) r is constant, no leakage,
//! iron with mu_r -> infinity) Ampere's law along the radial path, with H = (psi / r - B_r) / (mu0 mu_rec) in the
//! magnet and H = psi / (mu0 r) in the air, gives
//!   psi [ ln(21.5/21) + ln(30.5/21.5) / mu_rec + ln(32/30.5) ] = B_r * 0.009 / mu_rec
//!   -> psi = 0.027123 T m,  B(30.5 mm) = 0.889 T,  B(32 mm) = 0.848 T.
//! Pole-to-pole leakage (22 % of the pole pitch is air) and the finite iron permeability only lower the flux, so
//! the ring value at the magnet surface is an upper bound of the peak air-gap radial flux density (3 % allowed for the
//! element-wise constant flux density of Tri3 elements). On the pole axis the flux per radian B_r r must equal the ring
//! value within 3 %, and its mean over the magnet arc lie between 0.90 and 1.02 of it; the solver magnetises each
//! element along the local radial direction, as in the ring.

use crate::common::*;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D};
use omp::mag::materials::{BhCurve, MagMaterial, PmSpec};

const R_STATOR_OUTER: f64 = 0.057;
const H_STATOR: f64 = 0.025;
const AIR_GAP: f64 = 0.001;
const TH_MAGNET: f64 = 0.010;
const R_SHAFT: f64 = 0.0105;
const AXIAL_LENGTH: f64 = 0.080;
const N_POLES: usize = 6;
const MAGNET_BR: f64 = 1.28;
const MAGNET_MU_REC: f64 = 1.05;

#[test]
fn surface_magnet_rotor_air_gap_flux_density_follows_the_radial_ring_circuit() {
    let r_stat_in = R_STATOR_OUTER - H_STATOR; // 32 mm
    let r_rot_out = r_stat_in - AIR_GAP; // 31 mm
    let r_rot_core = r_rot_out - TH_MAGNET; // 21 mm

    let n40 = MagMaterial {
        name: "N40".into(),
        bh: BhCurve::linear(MAGNET_MU_REC),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: Some(PmSpec {
            br0: MAGNET_BR,
            mu_rec: MAGNET_MU_REC,
            hcj0: 9.5e5,
            alpha_br: 0.0,
            alpha_hcj: 0.0,
            t_ref: 25.0,
        }),
            mu_r_imag: 0.0,
    };
    let iron = MagMaterial {
        name: "SoftIron".into(),
        bh: BhCurve::linear(1500.0),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };

    // Build 6 alternating radial PM poles around the rotor + stator yoke + rotor core + air gap:
    let mut regs: Vec<(u32, Region)> = Vec::new();
    let mut air_feats = vec![union(Shape::Circle { center: [0.0, 0.0], r: R_STATOR_OUTER + 0.006 })];
    let stator_ring = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: R_STATOR_OUTER }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r_stat_in }),
    ];
    let rotor_core = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: r_rot_core }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: R_SHAFT }),
    ];
    air_feats.push(subtract(Shape::Circle { center: [0.0, 0.0], r: R_STATOR_OUTER }));
    air_feats.push(union(Shape::Circle { center: [0.0, 0.0], r: r_stat_in }));
    air_feats.push(subtract(Shape::Circle { center: [0.0, 0.0], r: r_rot_core }));
    air_feats.push(union(Shape::Circle { center: [0.0, 0.0], r: R_SHAFT }));

    // 6 magnet pole arcs (annular sectors, 9 mm thick, 78 % of the 60 deg pole pitch) at 60 deg spacing:
    let mut pm_dirs: Vec<[f64; 2]> = Vec::new();
    let mut pm_regions: Vec<Region> = Vec::new();
    let (r_pm_in, r_pm_out) = (r_rot_core + 0.5e-3, r_rot_out - 0.5e-3);
    let half_arc = (0.78 * 30.0_f64).to_radians();
    let n_arc = 12usize;
    for k in 0..N_POLES {
        let ang_deg = k as f64 * 60.0;
        let ang = ang_deg.to_radians();
        let mut pts: Vec<[f64; 2]> = Vec::with_capacity(2 * (n_arc + 1));
        for j in 0..=n_arc {
            let th = ang - half_arc + 2.0 * half_arc * j as f64 / n_arc as f64;
            pts.push([r_pm_out * th.cos(), r_pm_out * th.sin()]);
        }
        for j in (0..=n_arc).rev() {
            let th = ang - half_arc + 2.0 * half_arc * j as f64 / n_arc as f64;
            pts.push([r_pm_in * th.cos(), r_pm_in * th.sin()]);
        }
        let rect = Shape::Polygon { pts };
        air_feats.push(subtract(rect.clone()));
        pm_regions.push(Region::new(&[union(rect)]).unwrap());
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        pm_dirs.push([sign * ang.cos(), sign * ang.sin()]);
    }

    regs.push((0, Region::new(&air_feats).unwrap()));
    regs.push((1, Region::new(&stator_ring).unwrap()));
    regs.push((2, Region::new(&rotor_core).unwrap()));
    for (k, pr) in pm_regions.into_iter().enumerate() {
        regs.push(((3 + k) as u32, pr));
    }

    let mesh = mesh_multiregion_2d(
        &regs,
        &MeshParams { shape: ElemShape::Tri3, size: 0.002, min_size: 0.0004, growth: 1.25 },
        None,
    )
    .expect("PMSM 6-pole mesh");
    let mut fem = Fem2dModel::new(mesh, AXIAL_LENGTH).expect("Fem2dModel PMSM");
    fem.set_region(0, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    fem.set_region(1, RegionProp2D { mat: iron.clone(), ..Default::default() });
    fem.set_region(2, RegionProp2D { mat: iron, ..Default::default() });
    for (k, dir) in pm_dirs.into_iter().enumerate() {
        fem.set_region((3 + k) as u32, RegionProp2D { mat: n40.clone(), pm_dir: Some(dir), ..Default::default() });
    }
    // Radial magnetisation of every pole piece: the direction of each element is the radial unit vector at its
    // centroid, signed by the pole polarity (the pole-axis direction of the region is only the fallback).
    let dirs: Vec<Option<[f64; 2]>> = fem
        .elems
        .iter()
        .enumerate()
        .map(|(ei, elem)| {
            let reg = fem.mesh.elem_region_of(ei);
            (reg >= 3).then(|| {
                let (p0, p1, p2) = (fem.nodes[elem[0]], fem.nodes[elem[1]], fem.nodes[elem[2]]);
                let c = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0];
                let rad = c[0].hypot(c[1]);
                let sign = if (reg - 3) % 2 == 0 { 1.0 } else { -1.0 };
                [sign * c[0] / rad, sign * c[1] / rad]
            })
        })
        .collect();
    fem.set_elem_pm_dirs(dirs).unwrap();
    let r_bnd = R_STATOR_OUTER + 0.0055;
    let bnd: Vec<u32> = fem
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| ((p[0] * p[0] + p[1] * p[1]).sqrt() >= r_bnd).then_some(i as u32))
        .collect();
    fem.add_bc(Bc2D::Dirichlet { nodes: bnd.clone(), values: vec![0.0; bnd.len()] });
    fem.prepare().unwrap();
    let sol = fem.solve_static(&[]).unwrap();

    // Closed-form full ring with the drawn magnet extent (21.5 .. 30.5 mm) between iron at 21 and 32 mm.
    let (r_a, r_b, r_c, r_d) = (r_rot_core, r_rot_core + 0.5e-3, r_rot_out - 0.5e-3, r_stat_in);
    let psi = MAGNET_BR * (r_c - r_b) / MAGNET_MU_REC
        / ((r_b / r_a).ln() + (r_c / r_b).ln() / MAGNET_MU_REC + (r_d / r_c).ln());
    let b_ring = psi / r_c;

    // Air-gap radial flux density of pole 0 (axis along +x, positive polarity): the flux per radian B_r r is constant
    // across the gap. Elements with centroids 0.1 mm clear of the magnet surface and of the bore are sampled on the pole
    // axis (within 5 deg) and over the whole magnet arc (within 23.4 deg); `br_peak` is the largest |B_r| over the gap.
    let half_arc = (0.78 * 30.0_f64).to_radians();
    let (mut br_peak, mut psi_axis, mut n_axis, mut psi_arc, mut n_arc) = (0.0_f64, 0.0_f64, 0usize, 0.0_f64, 0usize);
    for (ei, elem) in fem.elems.iter().enumerate() {
        if fem.mesh.elem_region_of(ei) != 0 {
            continue;
        }
        let (p0, p1, p2) = (fem.nodes[elem[0]], fem.nodes[elem[1]], fem.nodes[elem[2]]);
        let c = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0];
        let rad = c[0].hypot(c[1]);
        if rad > r_c - 0.0005 && rad < r_d + 0.0005 {
            let br = (sol.elem_b[ei][0] * c[0] + sol.elem_b[ei][1] * c[1]) / rad;
            br_peak = br_peak.max(br.abs());
        }
        if rad > r_c + 1e-4 && rad < r_d - 1e-4 {
            let th = c[1].atan2(c[0]).abs();
            let flux_per_rad = (sol.elem_b[ei][0] * c[0] + sol.elem_b[ei][1] * c[1]) / rad * rad;
            if th < 5.0_f64.to_radians() {
                psi_axis += flux_per_rad;
                n_axis += 1;
            }
            if th < half_arc {
                psi_arc += flux_per_rad;
                n_arc += 1;
            }
        }
    }
    assert!(n_axis >= 3 && n_arc >= 10, "too few air-gap elements sampled: {n_axis} on the axis, {n_arc} over the arc");
    let (psi_axis, psi_arc) = (psi_axis / n_axis as f64, psi_arc / n_arc as f64);
    measure("br_peak", br_peak, b_ring);
    measure("psi_pole_axis", psi_axis, psi);
    measure("psi_pole_arc_mean", psi_arc, psi);
    // An independent finite-difference solution of the same section on a polar grid (0.125 mm x 0.5 deg, iron
    // mu_r = 1500, radial magnetisation) gives B_r r on the pole axis within 0.3 % of the ring value (0.8848 T at
    // 30.56 mm against 0.8864 T) and 3.4 % below it on average over the magnet arc (pole-to-pole leakage); the
    // largest |B_r| of the gap is 0.885 T on the axis. Bands: 3 % on the axis (element-wise constant B of Tri3), the
    // arc mean between 0.90 and 1.02 of the ring value, the peak at most 3 % above the ring value at the magnet.
    assert!(
        (psi_axis / psi - 1.0).abs() < 0.03,
        "B_r r on the pole axis = {psi_axis:.5} T m against the radial ring circuit {psi:.5} T m"
    );
    assert!(
        psi_arc / psi > 0.90 && psi_arc / psi < 1.02,
        "B_r r over the magnet arc = {psi_arc:.5} T m against the radial ring circuit {psi:.5} T m (0.90 .. 1.02)"
    );
    assert!(
        br_peak <= 1.03 * b_ring,
        "air-gap peak B_r = {br_peak:.3} T above the leakage-free radial ring value {b_ring:.3} T (+3 %)"
    );
}
