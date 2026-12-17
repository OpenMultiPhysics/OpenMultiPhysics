//! Direct kernel checks for `omp::mag::sliding` (2D circular sliding-band mortar coupling):
//!
//! 1. **Zero torque in a smooth uniform air gap:**
//!    A diametrically magnetized 2-pole permanent-magnet rotor ($\mathbf{M} = M_0 \hat{e}_x$, N42)
//!    inside a smooth, slotless, axisymmetric linear-iron stator ($\mu_r = 1000$, zero stator
//!    current) possesses exact $SO(2)$ rotational symmetry of the stator geometry. Therefore the
//!    total magnetic co-energy $W'(\theta_{\text{rot}})$ is constant and the electromagnetic
//!    cogging torque vanishes identically at every rotor angle:
//!    $$T_z(\theta_{\text{rot}}) = \frac{\partial W'}{\partial \theta_{\text{rot}}} = 0.$$
//!    Because $B_r$ and $B_\theta$ are strongly nonzero pointwise in the air gap ($B_{\max} > 0.25\text{ T}$),
//!    a vanishing Arkkio integral on both sides of the non-conforming mortar interface ($N_{\theta,s} = 72$,
//!    $N_{\theta,r} = 60$) verifies that the 1D sliding mortar introduces no spurious cogging torque.
//!
//! 2. **Rotational invariance to rotor mesh angle:**
//!    Adding a dipolar 2-pole stator winding ($\pm J_z$ in opposing $120^\circ$ sectors) produces a
//!    strong electromagnetic torque $T_z(\theta_{\text{phys}})$ on the 2-pole PM rotor. Rotating the
//!    rotor mesh nodes and rotor-frame magnetization vector rigidly by an arbitrary non-grid-aligned
//!    angle $\delta \in \{0.0, 0.27, -0.61, 1.43\}\text{ rad}$ while evaluating the sliding mortar at
//!    $\theta_{\text{shift}} = \theta_{\text{phys}} - \delta$ places the physical dipole at the exact
//!    same stator-frame angle $\theta_{\text{phys}}$ with completely different mortar segment
//!    intersections. The electromagnetic torque must be invariant to $\delta$, agree between the
//!    stator-side and rotor-side air-gap Arkkio integrals (action-reaction continuity across the
//!    mortar interface), and invert sign under a $\pi$ rotation ($T_z(\theta + \pi) = -T_z(\theta)$).
//!
//! # References
//! * A. Arkkio, "Analysis of induction motors based on the numerical solution of the magnetic field
//!   and circuit equations", *Acta Polytechnica Scandinavica*, El. Eng. Series No. 59, 1987.
//! * F. Bouillault, A. Buffa, Y. Maday, F. Rapetti, "The mortar edge element method in three
//!   dimensions: application to generating stations", *SIAM J. Sci. Comput.* 24(4):1303–1327, 2003.

use crate::common::rel;
use omp::fe::{ElemShape, Mesh};
use omp::mag::MU0;
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D, Winding2D};
use omp::mag::force::arkkio_torque_2d;
use omp::mag::materials::MagMaterial;
use omp::mag::sliding::{SlidingGeometry, SlidingInterface, SlidingModel2D};
use std::f64::consts::PI;

const DEPTH_M: f64 = 0.05;
const R_GAP: f64 = 0.033;

/// Builds a structured annular `Tri3` mesh from explicit radial stations `radii` and `nt` uniform
/// angular divisions shifted by `theta_offset` [rad], using alternating Union-Jack quad diagonals
/// `(ir + it) % 2` so that the discrete `Tri3` stiffness operator preserves reflection symmetry and
/// avoids chiral diagonal self-torque bias.
///
/// Returns `(mesh, inner_edges, outer_edges, inner_nodes, outer_nodes)`.
fn build_layered_annulus(
    radii: &[f64],
    nt: usize,
    theta_offset: f64,
    reg_fn: impl Fn(usize, f64, f64) -> u32,
) -> (Mesh, Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>, Vec<u32>) {
    let nr = radii.len() - 1;
    let mut nodes = Vec::with_capacity((nr + 1) * nt);
    for &r in radii {
        for it in 0..nt {
            let th = theta_offset + 2.0 * PI * (it as f64) / (nt as f64);
            nodes.push([r * th.cos(), r * th.sin(), 0.0]);
        }
    }
    let mut elems = Vec::with_capacity(2 * nr * nt);
    let mut elem_region = Vec::with_capacity(2 * nr * nt);
    for ir in 0..nr {
        for it in 0..nt {
            let it1 = (it + 1) % nt;
            let n00 = (ir * nt + it) as u32;
            let n01 = (ir * nt + it1) as u32;
            let n10 = ((ir + 1) * nt + it) as u32;
            let n11 = ((ir + 1) * nt + it1) as u32;
            // Alternate quad diagonals (Union-Jack pattern) to eliminate chiral Tri3 anisotropy bias.
            let tris = if (ir + it) % 2 == 0 {
                [[n00, n10, n11], [n00, n11, n01]]
            } else {
                [[n00, n10, n01], [n10, n11, n01]]
            };
            for tri in tris {
                let cx = (nodes[tri[0] as usize][0] + nodes[tri[1] as usize][0] + nodes[tri[2] as usize][0]) / 3.0;
                let cy = (nodes[tri[0] as usize][1] + nodes[tri[1] as usize][1] + nodes[tri[2] as usize][1]) / 3.0;
                elem_region.push(reg_fn(ir, cx, cy));
                elems.push(tri.to_vec());
            }
        }
    }
    let inner_edges: Vec<[u32; 3]> = (0..nt).map(|it| [it as u32, ((it + 1) % nt) as u32, u32::MAX]).collect();
    let outer_edges: Vec<[u32; 3]> =
        (0..nt).map(|it| [(nr * nt + it) as u32, (nr * nt + (it + 1) % nt) as u32, u32::MAX]).collect();
    let inner_nodes: Vec<u32> = (0..nt).map(|it| it as u32).collect();
    let outer_nodes: Vec<u32> = (0..nt).map(|it| (nr * nt + it) as u32).collect();
    let mesh = Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region, ..Default::default() };
    (mesh, inner_edges, outer_edges, inner_nodes, outer_nodes)
}

/// Builds a smooth circular stator + diametrically magnetized 2-pole PM rotor coupled across a
/// non-conforming sliding mortar interface (`nt_stator = 72`, `nt_rotor = 60`).
///
/// The rotor mesh nodes and rotor-frame magnetization vector are rotated by `rotor_mesh_offset`
/// [rad]. When `with_winding` is true, opposing 120° coil sectors carry a 2-pole winding.
fn build_sliding_dipole_model(with_winding: bool, rotor_mesh_offset: f64) -> SlidingModel2D {
    let s_radii = [R_GAP, 0.0355, 0.038, 0.042, 0.046, 0.053, 0.060];
    let (s_mesh, s_in_edges, _, _, s_out_nodes) = build_layered_annulus(&s_radii, 72, 0.0, |ir, cx, cy| {
        if ir < 2 {
            1 // stator-side air gap [0.033, 0.038]
        } else if ir < 4 {
            if !with_winding {
                1 // smooth air region
            } else {
                let th = cy.atan2(cx); // (-pi, pi]
                if th.abs() < PI / 3.0 {
                    3 // positive coil arm
                } else if (PI - th.abs()) < PI / 3.0 {
                    4 // negative coil arm
                } else {
                    1 // inter-coil air
                }
            }
        } else {
            2 // smooth linear iron yoke [0.046, 0.060]
        }
    });

    let r_radii = [0.016, 0.0205, 0.025, 0.0275, 0.030, 0.0315, R_GAP];
    let (r_mesh, _, r_out_edges, _, _) = build_layered_annulus(&r_radii, 60, rotor_mesh_offset, |ir, _, _| {
        if ir < 2 {
            11 // smooth linear iron rotor core [0.016, 0.025]
        } else if ir < 4 {
            12 // diametric PM ring [0.025, 0.030]
        } else {
            10 // rotor-side air gap [0.030, 0.033]
        }
    });

    let mut stator = Fem2dModel::new(s_mesh, DEPTH_M).expect("stator Fem2dModel");
    stator.set_region(1, RegionProp2D::default());
    stator.set_region(
        2,
        RegionProp2D { mat: MagMaterial { name: "LinearIron".into(), bh: omp::mag::materials::BhCurve::linear(1000.0), ..MagMaterial::air() }, sigma_override: Some(0.0), ..Default::default() },
    );
    if with_winding {
        stator.set_region(3, RegionProp2D { mat: MagMaterial::air(), sigma_override: Some(0.0), ..Default::default() });
        stator.set_region(4, RegionProp2D { mat: MagMaterial::air(), sigma_override: Some(0.0), ..Default::default() });
        stator.add_winding(Winding2D {
            name: "DipoleCoil".into(),
            arms: vec![(3, 1.0), (4, -1.0)],
            turns: 40.0,
            r_dc: 0.25,
            l_end: 0.0,
            ..Default::default()
        });
    }
    stator.add_bc(Bc2D::Dirichlet { nodes: s_out_nodes.clone(), values: vec![0.0; s_out_nodes.len()] });

    let mut rotor = Fem2dModel::new(r_mesh, DEPTH_M).expect("rotor Fem2dModel");
    rotor.set_region(10, RegionProp2D::default());
    rotor.set_region(
        11,
        RegionProp2D { mat: MagMaterial { name: "LinearIron".into(), bh: omp::mag::materials::BhCurve::linear(1000.0), ..MagMaterial::air() }, sigma_override: Some(0.0), ..Default::default() },
    );
    rotor.set_region(
        12,
        RegionProp2D {
            mat: MagMaterial::preset("N42"),
            sigma_override: Some(0.0),
            pm_dir: Some([rotor_mesh_offset.cos(), rotor_mesh_offset.sin()]),
            ..Default::default()
        },
    );

    let iface = SlidingInterface {
        geom: SlidingGeometry::Circular {
            center: [0.0, 0.0],
            radius: R_GAP,
            period_rad: 2.0 * PI,
            anti_periodic: false,
        },
        stator_edges: s_in_edges,
        rotor_edges: r_out_edges,
    };
    SlidingModel2D::new(stator, rotor, iface)
}

#[test]
fn sliding_band_zero_torque_in_smooth_uniform_air_gap() {
    let mut model = build_sliding_dipole_model(false, 0.0);

    for &shift in &[0.0, 0.17, 0.53, 1.29] {
        let sol = model.solve_static(shift, &[], &[]).expect("smooth-gap static solve");
        assert!(
            sol.stator.max_b > 0.25 && sol.rotor.max_b > 0.25,
            "shift = {shift}: expected strong PM dipole air-gap field > 0.25 T, got stator={:.4} T, rotor={:.4} T",
            sol.stator.max_b,
            sol.rotor.max_b
        );

        let tz_stator = arkkio_torque_2d(&model.stator, &sol.stator, [0.0, 0.0], R_GAP, 0.038, Some(&[1]), 1.0)
            .expect("stator Arkkio torque");
        let tz_rotor = arkkio_torque_2d(&model.rotor, &sol.rotor, [0.0, 0.0], 0.030, R_GAP, Some(&[10]), 1.0)
            .expect("rotor Arkkio torque");

        // Characteristic Maxwell shear torque scale T_scale = L * pi * r^2 * B^2 / (2 * mu0).
        let t_scale = DEPTH_M * PI * R_GAP * R_GAP * sol.stator.max_b * sol.stator.max_b / (2.0 * MU0);
        // Tolerance 1e-3 * T_scale (~0.01 N*m) accounts for Tri3 angular chord discretization
        // across the non-conforming 72 / 60 segment mortar interface.
        let tol = (1.0e-3 * t_scale).min(0.01);
        assert!(
            tz_stator.abs() < tol,
            "shift = {shift}: smooth-gap stator Arkkio torque {tz_stator:.4e} N*m exceeds {tol:.3e} N*m (T_scale = {t_scale:.3} N*m)"
        );
        assert!(
            tz_rotor.abs() < tol,
            "shift = {shift}: smooth-gap rotor Arkkio torque {tz_rotor:.4e} N*m exceeds {tol:.3e} N*m (T_scale = {t_scale:.3} N*m)"
        );
    }
}

#[test]
fn sliding_band_torque_invariant_to_rotor_mesh_angle() {
    let theta_phys = 0.35_f64;
    let current_a = 15.0_f64;
    let offsets = [0.0_f64, 0.27, -0.61, 1.43];

    let mut stator_torques = Vec::with_capacity(offsets.len());
    let mut rotor_torques = Vec::with_capacity(offsets.len());

    for &delta in &offsets {
        let mut model = build_sliding_dipole_model(true, delta);
        let shift = theta_phys - delta;
        let sol = model.solve_static(shift, &[current_a], &[]).expect("loaded static solve");
        let tz_s = arkkio_torque_2d(&model.stator, &sol.stator, [0.0, 0.0], R_GAP, 0.038, Some(&[1]), 1.0)
            .expect("stator Arkkio torque");
        let tz_r = arkkio_torque_2d(&model.rotor, &sol.rotor, [0.0, 0.0], 0.030, R_GAP, Some(&[10]), 1.0)
            .expect("rotor Arkkio torque");

        // Action-reaction continuity across the sliding mortar boundary: both air-gap shells
        // enclose the rotor and must report the same electromagnetic torque within 2%
        // (linear Tri3 B-field jump across the two-layer air gap).
        assert!(
            rel(tz_r, tz_s) < 0.02,
            "delta = {delta}: stator/rotor Arkkio mismatch: tz_s = {tz_s:.6} N*m vs tz_r = {tz_r:.6} N*m (rel = {:.3e})",
            rel(tz_r, tz_s)
        );
        stator_torques.push(tz_s);
        rotor_torques.push(tz_r);
    }

    let t_ref_s = stator_torques[0];
    let t_ref_r = rotor_torques[0];
    // Stator winding (+J_z around +x, -J_z around -x) produces a bore field along -y, so a rotor
    // dipole at theta_phys = +0.35 rad experiences negative torque T_z = (m x B)_z < 0 pulling it
    // clockwise toward -pi/2. Exact 2D cylindrical n=1 harmonic BVP for N42 (B_r = 1.28 T,
    // mu_rec = 1.05, 40 turns x 15 A in 120 deg opposing sectors) gives T_z(0.35) = -0.4882 N*m.
    let t_analytic = -0.4882_f64;
    assert!(
        t_ref_s < 0.0 && rel(t_ref_s, t_analytic) < 0.05,
        "dipolar torque at theta_phys = {theta_phys}: got {t_ref_s:.6} N*m vs analytic {t_analytic:.4} N*m (rel = {:.3e})",
        rel(t_ref_s, t_analytic)
    );

    // Rotational invariance to rotor mesh angle: torque must be independent of the non-grid-aligned
    // mesh offset delta within 1% (Tri3 discretization on nt_s = 72, nt_r = 60).
    for (k, &delta) in offsets.iter().enumerate().skip(1) {
        let err_s = rel(stator_torques[k], t_ref_s);
        let err_r = rel(rotor_torques[k], t_ref_r);
        assert!(
            err_s < 0.01,
            "stator torque varied with rotor mesh angle delta = {delta}: {:.6} vs {:.6} N*m (rel = {err_s:.3e})",
            stator_torques[k],
            t_ref_s
        );
        assert!(
            err_r < 0.01,
            "rotor torque varied with rotor mesh angle delta = {delta}: {:.6} vs {:.6} N*m (rel = {err_r:.3e})",
            rotor_torques[k],
            t_ref_r
        );
    }

    // Half-turn dipole reversal symmetry: T_z(theta_phys + pi) = -T_z(theta_phys).
    let mut model_flip = build_sliding_dipole_model(true, 0.27);
    let sol_flip = model_flip.solve_static(theta_phys + PI - 0.27, &[current_a], &[]).expect("flipped static solve");
    let tz_flip = arkkio_torque_2d(&model_flip.stator, &sol_flip.stator, [0.0, 0.0], R_GAP, 0.038, Some(&[1]), 1.0)
        .expect("flipped Arkkio torque");
    assert!(
        rel(tz_flip, -t_ref_s) < 0.01,
        "half-turn polarity reversal failed: T(theta+pi) = {tz_flip:.6} vs -T(theta) = {:.6} N*m (rel = {:.3e})",
        -t_ref_s,
        rel(tz_flip, -t_ref_s)
    );
}
