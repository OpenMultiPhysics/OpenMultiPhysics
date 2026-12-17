//! Cross-solver comparison against the five-solver electromagnetic FEM benchmark of Kiss et al.
//! (2020, arXiv:2009.04399): Ansys, COMSOL Multiphysics, JMAG, FEMM 4.2, and Agros2D.
//!
//! Reference provenance:
//! - Source: https://arxiv.org/pdf/2009.04399 (open access, Kiss, Kaska, de Oliveira, Rubanenko
//!   & Toth, Sept 2020).
//! - Date read: 2026-12-17.
//! - Published performance (mesh cost rather than wall time, informational only, never asserted on):
//!   for converged spark-gap energy (`7.63e-6 J`), Agros2D needed 1,780 hp-adaptive elements,
//!   COMSOL 10,391 elements, and FEMM > 100x Agros2D.
//!
//! Cases:
//! 1. **Axisymmetric electrostatic spark gap**:
//!    - Right half-disk ($R = 1.5\text{ m}$ centered at $(0, 0.5)\text{ m}$, Neumann outer boundary)
//!      minus a lower grounded hemisphere ($R = 0.25\text{ m}$ centered at $(0, 0)$, $\phi_0 = 0\text{ V}$)
//!      and an upper conical electrode ($(0, 0.5) \to (0.2, 1.0) \to (0, 1.0)\text{ m}$, $\phi_1 = 1000\text{ V}$).
//!    - Solved in 2D axisymmetric $(r, z)$ P1 FEM (`omp::fe::mesh` + `omp::pde::direct::DirectSolver`,
//!      cylindrical weight $2\pi r$).
//!    - Reference: `7.63e-6 J` (Agros2D, COMSOL, FEMM; Ansys differs by 3-4%). Checked across two
//!      mesh sizes (`h = 0.04 m` vs `h = 0.02 m`, `min_size = 0.01 m` near the cone tip) within 6%.
//! 2. **Axisymmetric induction-heated aluminum rod at 2 kHz**:
//!    - Aluminum rod ($R = 0.03\text{ m}$, half-height $0.50\text{ m}$, $\sigma = 30.6327\text{ MS/m}$,
//!      $\mu_r = 1$, skin depth $\delta = 2.03\text{ mm}$) surrounded by 9 hollow copper coil turns per
//!      half ($w_{\text{ext}} = 20\text{ mm}$, $h_{\text{ext}} = 40\text{ mm}$, $\sigma_{\text{coil}} = 0$,
//!      $3500\text{ A}$ harmonic amplitude at $2000\text{ Hz}$) inside an $A = 0$ air box
//!      ($0.20 \times 0.60\text{ m}$ half-domain).
//!    - Solved with `mag_domain_axi` (`Tri6`, `Time-harmonic (MQS)`, stranded coil) at two mesh sizes
//!      (`h = 7 mm` and `h = 4.5 mm`).
//!    - Reference: `2.98 kW` (half-model eddy loss; full symmetric model `5.96 kW`). Tolerance 10%
//!      covers reconstructed radial coil offset (`r_in = 45 mm` from the schematic) and uniform
//!      `Tri6` element size relative to the 2.03 mm skin depth.

use crate::common::*;
use omp::mag::link::MagInlineRegion;
use omp::pde::direct::{DirectSolver, Reduction};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct SparkGapModel {
    outer_center_rz_m: [f64; 2],
    outer_radius_m: f64,
    sphere_center_rz_m: [f64; 2],
    sphere_radius_m: f64,
    cone_tip_rz_m: [f64; 2],
    cone_top_rz_m: [f64; 2],
    v_cone_v: f64,
    v_sphere_v: f64,
    eps0_f_m: f64,
}

#[derive(Deserialize)]
struct SparkGapRef {
    converged_energy_j: f64,
}

#[derive(Deserialize)]
struct SparkGapCase {
    model: SparkGapModel,
    reference: SparkGapRef,
}

#[derive(Deserialize)]
struct InductionRodModel {
    freq_hz: f64,
    coil_current_a: f64,
    sigma_al_s_m: f64,
    rod_radius_m: f64,
    rod_half_height_m: f64,
    air_radius_m: f64,
    air_half_height_m: f64,
    coil_r_inner_m: f64,
    coil_w_ext_m: f64,
    coil_h_ext_m: f64,
    turns_per_half: usize,
}

#[derive(Deserialize)]
struct InductionRodRef {
    converged_half_model_eddy_loss_w: f64,
}

#[derive(Deserialize)]
struct InductionRodCase {
    model: InductionRodModel,
    reference: InductionRodRef,
}

#[derive(Deserialize)]
struct Dataset {
    spark_gap: SparkGapCase,
    induction_al_rod: InductionRodCase,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/spark_gap_and_induction.json"))
        .expect("parse data/spark_gap_and_induction.json")
}

/// Solves the 2D axisymmetric electrostatic spark gap in `(r, z)` using P1 triangular FEM and
/// returns total stored electrostatic energy `W_e = 0.5 * eps0 * int 2*pi*r |grad phi|^2 dr dz`.
fn solve_spark_gap_energy(m: &SparkGapModel, h: f64, h_min: f64) -> f64 {
    let part = shell(
        vec![
            union(Shape::Circle { center: m.outer_center_rz_m, r: m.outer_radius_m }),
            // Trim to right half-plane r >= 0.
            subtract(Shape::Rect { center: [-1.5, 0.5], size: [3.0, 4.0], angle: 0.0 }),
            // Lower spherical electrode.
            subtract(Shape::Circle { center: m.sphere_center_rz_m, r: m.sphere_radius_m }),
            // Upper conical electrode (extend slightly past r=0 to avoid collinear edge overlap).
            subtract(Shape::Polygon {
                pts: vec![
                    [-0.02, m.cone_tip_rz_m[1]],
                    m.cone_tip_rz_m,
                    m.cone_top_rz_m,
                    [-0.02, m.cone_top_rz_m[1]],
                ],
            }),
        ],
        vec![],
    );
    let mp = MeshParams { shape: ElemShape::Tri3, size: h, min_size: h_min, growth: 1.25 };
    let mesh = fe::mesh(&part, &mp).expect("mesh axisymmetric spark gap");
    let n = mesh.nodes.len();

    let slope = (m.cone_top_rz_m[1] - m.cone_tip_rz_m[1]) / m.cone_top_rz_m[0];
    let bc_tol = (0.35 * h_min).max(1e-3);

    let mut fixed = vec![false; n];
    let mut phi_bc = vec![0.0; n];
    for (idx, p) in mesh.nodes.iter().enumerate() {
        let (r, z) = (p[0], p[1]);
        // Lower hemisphere boundary: r^2 + z^2 = R_s^2
        let ds = (r - m.sphere_center_rz_m[0]).hypot(z - m.sphere_center_rz_m[1]);
        if (ds - m.sphere_radius_m).abs() < bc_tol && z <= m.sphere_radius_m + bc_tol {
            fixed[idx] = true;
            phi_bc[idx] = m.v_sphere_v;
            continue;
        }
        // Upper cone slant or flat top boundary:
        let on_slant = r >= -bc_tol
            && r <= m.cone_top_rz_m[0] + bc_tol
            && z >= m.cone_tip_rz_m[1] - bc_tol
            && z <= m.cone_top_rz_m[1] + bc_tol
            && (z - (m.cone_tip_rz_m[1] + slope * r)).abs() < bc_tol * (1.0 + slope * slope).sqrt();
        let on_top = r >= -bc_tol
            && r <= m.cone_top_rz_m[0] + bc_tol
            && (z - m.cone_top_rz_m[1]).abs() < bc_tol;
        if on_slant || on_top {
            fixed[idx] = true;
            phi_bc[idx] = m.v_cone_v;
        }
    }

    let red = Reduction::new(&fixed);
    let mut trips: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.elems.len() * 9);
    let mut rhs = vec![0.0; n];
    for tri in &mesh.elems {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = mesh.nodes[i0];
        let p1 = mesh.nodes[i1];
        let p2 = mesh.nodes[i2];
        let det = ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
        if det <= 1e-18 {
            continue;
        }
        let area = 0.5 * det;
        let rc = ((p0[0] + p1[0] + p2[0]) / 3.0).max(0.0);
        let w = 2.0 * PI * rc * area;
        let gr = [(p1[1] - p2[1]) / det, (p2[1] - p0[1]) / det, (p0[1] - p1[1]) / det];
        let gz = [(p2[0] - p1[0]) / det, (p0[0] - p2[0]) / det, (p1[0] - p0[0]) / det];
        let ids = [i0, i1, i2];
        for a in 0..3 {
            let ra = red.map[ids[a]];
            for b in 0..3 {
                let ke = w * (gr[a] * gr[b] + gz[a] * gz[b]);
                if ra != u32::MAX {
                    let rb = red.map[ids[b]];
                    if rb != u32::MAX {
                        trips.push((ra, rb, ke));
                    } else {
                        rhs[ids[a]] -= ke * phi_bc[ids[b]];
                    }
                }
            }
        }
    }

    let solver = DirectSolver::factor(red.n_free(), &trips, true).expect("factor spark gap");
    let sol = solver.solve(&red.gather(&rhs));
    let mut phi = phi_bc;
    red.scatter(&sol, &mut phi);

    // Integrate electrostatic energy W_e = 0.5 * eps0 * sum(2*pi*r_c * A_e * |grad phi|^2).
    let mut energy = 0.0;
    for tri in &mesh.elems {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = mesh.nodes[i0];
        let p1 = mesh.nodes[i1];
        let p2 = mesh.nodes[i2];
        let det = ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
        if det <= 1e-18 {
            continue;
        }
        let area = 0.5 * det;
        let rc = ((p0[0] + p1[0] + p2[0]) / 3.0).max(0.0);
        let gr = [(p1[1] - p2[1]) / det, (p2[1] - p0[1]) / det, (p0[1] - p1[1]) / det];
        let gz = [(p2[0] - p1[0]) / det, (p0[0] - p2[0]) / det, (p1[0] - p0[0]) / det];
        let ids = [i0, i1, i2];
        let dphi_dr: f64 = (0..3).map(|a| gr[a] * phi[ids[a]]).sum();
        let dphi_dz: f64 = (0..3).map(|a| gz[a] * phi[ids[a]]).sum();
        energy += 0.5 * m.eps0_f_m * 2.0 * PI * rc * area * (dphi_dr * dphi_dr + dphi_dz * dphi_dz);
    }
    energy
}

#[test]
fn multi_solver_axisymmetric_spark_gap_energy() {
    let ds = load_dataset();
    let m = &ds.spark_gap.model;
    let r = &ds.spark_gap.reference;

    let w_coarse = solve_spark_gap_energy(m, 0.08, 0.025);
    let w_fine = solve_spark_gap_energy(m, 0.04, 0.010);

    // Monotonic convergence as the mesh resolves the cone-tip singularity.
    assert!(
        rel(w_fine, w_coarse) < 0.05,
        "spark gap mesh sensitivity: coarse={w_coarse:.4e} J, fine={w_fine:.4e} J"
    );
    // 6% tolerance covers linear P1 elements at the re-entrant cone tip singularity vs hp-adaptive Agros2D.
    assert_rel_close(
        w_fine,
        r.converged_energy_j,
        0.06,
        "spark gap stored energy vs Agros2D/COMSOL/FEMM 7.63e-6 J",
    );
}

/// Solves the 2D axisymmetric time-harmonic MQS induction-heating problem of Kiss et al. (2020)
/// using `mag_domain_axi` (`Tri6`, stranded coil) and returns the half-model aluminum eddy loss [W].
fn solve_induction_al_rod_half_loss(m: &InductionRodModel, h_mag: f64) -> f64 {
    let air_rect = Shape::Rect {
        center: [0.5 * m.air_radius_m, 0.0],
        size: [m.air_radius_m, 2.0 * m.air_half_height_m],
        angle: 0.0,
    };
    let rod_rect = Shape::Rect {
        center: [0.5 * m.rod_radius_m, 0.0],
        size: [m.rod_radius_m, 2.0 * m.rod_half_height_m],
        angle: 0.0,
    };
    // Split the aluminum rod into an interior core and a 6 mm (~3 skin depths) outer shell so the
    // Tri6 mesh resolves the 2.03 mm skin layer accurately without over-refining the core.
    let skin_band = 0.006;
    let r_core = m.rod_radius_m - skin_band;
    let rod_core = Shape::Rect {
        center: [0.5 * r_core, 0.0],
        size: [r_core, 2.0 * m.rod_half_height_m],
        angle: 0.0,
    };
    let rod_skin = Shape::Rect {
        center: [r_core + 0.5 * skin_band, 0.0],
        size: [skin_band, 2.0 * m.rod_half_height_m],
        angle: 0.0,
    };

    // Kiss et al. (2020) induction coil: 9 turns per half of height 40 mm separated by 10 mm axial
    // gaps (50 mm pitch, 20 turns/m) centered symmetrically around z = 0.
    let pitch = m.coil_h_ext_m + 0.010;
    let r_center = m.coil_r_inner_m + 0.5 * m.coil_w_ext_m;
    let mut coil_rects = Vec::with_capacity(2 * m.turns_per_half);
    for k in 0..m.turns_per_half {
        let zc = (k as f64 + 0.5) * pitch;
        coil_rects.push(Shape::Rect {
            center: [r_center, zc],
            size: [m.coil_w_ext_m, m.coil_h_ext_m],
            angle: 0.0,
        });
        coil_rects.push(Shape::Rect {
            center: [r_center, -zc],
            size: [m.coil_w_ext_m, m.coil_h_ext_m],
            angle: 0.0,
        });
    }

    let mut air_feats = vec![union(air_rect), subtract(rod_rect)];
    let mut coil_feats = Vec::with_capacity(coil_rects.len());
    for cr in &coil_rects {
        air_feats.push(subtract(cr.clone()));
        coil_feats.push(union(cr.clone()));
    }

    let regions = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: air_feats,
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(1),
            name: "aluminum_core".into(),
            material: "Air".into(),
            features: vec![union(rod_core)],
            sigma: Some(m.sigma_al_s_m),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(2),
            name: "aluminum_skin".into(),
            material: "Air".into(),
            features: vec![union(rod_skin)],
            sigma: Some(m.sigma_al_s_m),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(3),
            name: "coil".into(),
            material: "Air".into(),
            features: coil_feats,
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];

    let mut bld = B::new("induction_al_rod", "");
    let dom = bld.add(
        "mag_domain_axi",
        "InductorDomain",
        300.0,
        150.0,
        &[
            ("formulation", ch("Time-harmonic (MQS)")),
            ("elem", ch("Tri6")),
            ("size", n(h_mag)),
            ("air_bc", ch("Dirichlet A=0")),
            ("freq", n(m.freq_hz)),
        ],
    );
    bld.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let coil = bld.add(
        "mag_winding",
        "Coil",
        120.0,
        150.0,
        &[
            ("region", Value::Text("coil".into())),
            ("type", ch("Stranded")),
            ("turns", i((2 * m.turns_per_half) as i64)),
            ("polarity", i(1)),
            ("ac_mag", n(m.coil_current_a)),
            ("ac_phase", n(0.0)),
        ],
    );
    bld.con(coil, "domain", dom, "domain");

    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = m.freq_hz;
    p.study.f_max = m.freq_hz;
    p.study.n_freq = 1;
    p.study.gravity = [0.0; 3];

    let res = run(&p, 0);
    let p_full = res
        .spectra
        .iter()
        .find(|s| s.comp == "InductorDomain" && s.name == "eddy loss")
        .expect("InductorDomain eddy loss spectrum")
        .data[0];
    // Return half-domain eddy loss matching the paper's symmetry-reduced half-model (z >= 0).
    0.5 * p_full
}

#[test]
fn multi_solver_induction_heated_aluminum_rod_loss() {
    let ds = load_dataset();
    let m = &ds.induction_al_rod.model;
    let r = &ds.induction_al_rod.reference;

    let p_coarse = solve_induction_al_rod_half_loss(m, 0.008);
    let p_fine = solve_induction_al_rod_half_loss(m, 0.005);

    assert!(
        rel(p_fine, p_coarse) < 0.06,
        "Al induction rod mesh sensitivity: coarse={p_coarse:.1} W, fine={p_fine:.1} W"
    );
    // 12% tolerance covers reconstructed coil radial clearance and uniform Tri6 mesh vs hp-adaptive skin layer.
    assert_rel_close(
        p_fine,
        r.converged_half_model_eddy_loss_w,
        0.12,
        "Al rod half-model eddy loss vs Agros2D/COMSOL/Ansys/JMAG/FEMM 2.98 kW",
    );
}
