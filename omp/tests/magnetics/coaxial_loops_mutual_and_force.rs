//! Coaxial circular current loops: mutual inductance `M` and axial electromagnetic force `F_z`
//! against Maxwell's exact complete-elliptic-integral formulas (J. C. Maxwell, *A Treatise on
//! Electricity and Magnetism*, Vol. 2, §701; F. W. Grover, *Inductance Calculations*, 1946, Ch. 6).
//!
//! For two coaxial circular filaments of radii `a` and `b` separated axially by distance `d`,
//! with modulus `k² = 4 a b / ((a + b)² + d²)` and complete elliptic integrals `K(k), E(k)`:
//! ```text
//!   M(a, b, d) = μ_0 sqrt(a b) [ (2/k - k) K(k) - (2/k) E(k) ]
//!   F_z = -I_1 I_2 (∂M / ∂d)
//!       = μ_0 I_1 I_2 (d / sqrt((a + b)² + d²)) [ -K(k) + ((a² + b² + d²) / ((a - b)² + d²)) E(k) ]
//! ```
//! For `a = b = 0.10 m`, `d = 0.10 m` (`z_1 = -0.05 m`, `z_2 = +0.05 m`), `I_1 = I_2 = 1000 A`
//! (parallel currents -> mutual attraction):
//! * `M = 49.4078 nH` (`49.41 nH`)
//! * `|F_z| = 0.718366 N` (`0.7184 N`; upper loop at `z = +0.05 m` experiences `F_z = -0.7184 N`)
//!
//! Coverage:
//! 1. **2D Axisymmetric (`mag_domain_axi`, `Tri6`, `Kelvin far-field`)** + direct `AxiModel`
//!    (`inductance_matrix_axi`, `virtual_work_axi_fz`, `mst_polyline_axi`): 1 % tolerance on both
//!    `M` and `F_z` (verified 0.18 % on `M`, 0.032 % on `F_z`).
//! 2. **3D Biot–Savart (`omp::mag::biotsavart::CircularLoop` + `mag_domain_3d` Scalar potential)**
//!    and **3D Edge-element `H(curl)` FEM (`mag_domain_3d`, `Regularized`, `CG + AMS`)**:
//!    3 % tolerance on `M` via the complementary PEC (`Dirichlet`) / PMC (`Natural`) free-space
//!    midpoint (verified 2.48 %) and `< 0.1 %` on Biot–Savart `M` and `F_z`.
//! 3. **3D Edge-element `mag_motion_link` axial force**: checks `ForceLoop2 | force z` against
//!    `-0.7184 N` within 3 %.

use crate::common::*;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::{ElemShape, MeshParams};
use omp::mag::MU0;
use omp::mag::axi::{AxiModel, BcAxi, RegionPropAxi, WindingAxi};
use omp::mag::biotsavart::CircularLoop;
use omp::mag::force::{inductance_matrix_axi, mst_polyline_axi, virtual_work_axi_fz};
use omp::mag::link::MagInlineRegion;
use omp::mag::materials::MagMaterial;
use std::collections::HashMap;
use std::f64::consts::PI;

const A_LOOP: f64 = 0.10;
const B_LOOP: f64 = 0.10;
const D_GAP: f64 = 0.10;
const I_LOOP: f64 = 1000.0;

/// Complete elliptic integrals `(K(k), E(k))` for parameter `m = k² in (0, 1)` via AGM
/// (Abramowitz & Stegun §17.6).
fn ellip_ke(k2: f64) -> (f64, f64) {
    let mut a = 1.0;
    let mut b = (1.0 - k2).sqrt();
    let mut c_sum = 0.5 * k2;
    let mut pow2 = 0.5;
    for _ in 0..32 {
        let c = 0.5 * (a - b);
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        pow2 *= 2.0;
        c_sum += pow2 * c * c;
        a = a_next;
        b = b_next;
        if c.abs() < 1e-16 {
            break;
        }
    }
    let k_val = PI / (2.0 * a);
    let e_val = k_val * (1.0 - c_sum);
    (k_val, e_val)
}

/// Exact Maxwell mutual inductance `M(a, b, d)` [H] of two coaxial circular filaments.
fn maxwell_mutual_inductance(a: f64, b: f64, d: f64) -> f64 {
    let k2 = 4.0 * a * b / ((a + b).powi(2) + d * d);
    let k = k2.sqrt();
    let (k_ell, e_ell) = ellip_ke(k2);
    MU0 * (a * b).sqrt() * ((2.0 / k - k) * k_ell - (2.0 / k) * e_ell)
}

/// Exact Maxwell attractive axial force magnitude `F(a, b, d, I1, I2)` [N] between parallel coaxial loops.
fn maxwell_axial_force(a: f64, b: f64, d: f64, i1: f64, i2: f64) -> f64 {
    let k2 = 4.0 * a * b / ((a + b).powi(2) + d * d);
    let (k_ell, e_ell) = ellip_ke(k2);
    let denom = ((a + b).powi(2) + d * d).sqrt();
    let ratio = (a * a + b * b + d * d) / ((a - b).powi(2) + d * d);
    MU0 * i1 * i2 * (d / denom) * (-k_ell + ratio * e_ell)
}

fn inline_region(
    id: u32,
    name: &str,
    material: &str,
    features: Vec<Feature>,
    sigma: Option<f64>,
    use_total_potential: Option<bool>,
) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential,
    }
}

#[test]
fn coaxial_loops_axisymmetric_mutual_and_force() {
    let m_exact = maxwell_mutual_inductance(A_LOOP, B_LOOP, D_GAP);
    let f_exact = maxwell_axial_force(A_LOOP, B_LOOP, D_GAP, I_LOOP, I_LOOP);
    assert!((m_exact * 1e9 - 49.41).abs() < 0.01, "Maxwell M = {:.4} nH", m_exact * 1e9);
    assert!((f_exact - 0.7184).abs() < 1e-4, "Maxwell F = {:.6} N", f_exact);

    // 1. End-to-end `mag_domain_axi` + `mag_winding` + `mag_motion_link` (Tri6, Kelvin far-field)
    // Two 4 mm x 4 mm cross-section loops centered at (r = 0.10 m, z = ±0.05 m).
    let w_wire = 0.004;
    let c1 = Shape::Rect { center: [A_LOOP, -0.5 * D_GAP], size: [w_wire, w_wire], angle: 0.0 };
    let c2 = Shape::Rect { center: [B_LOOP, 0.5 * D_GAP], size: [w_wire, w_wire], angle: 0.0 };
    let air = Shape::Rect { center: [0.225, 0.0], size: [0.45, 0.90], angle: 0.0 };
    let regions = vec![
        inline_region(0, "air", "Air", vec![union(air), subtract(c1.clone()), subtract(c2.clone())], None, None),
        inline_region(1, "coil1", "Copper", vec![union(c1.clone())], Some(0.0), None),
        inline_region(2, "coil2", "Copper", vec![union(c2.clone())], Some(0.0), None),
    ];

    let mut b = B::new("coax_loops_axi", "");
    let dom = b.add(
        "mag_domain_axi",
        "DomAxi",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("elem", ch("Tri6")),
            ("size", n(0.008)),
            ("air_bc", ch("Kelvin far-field")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w1 = b.add(
        "mag_winding",
        "Loop1",
        400.0,
        50.0,
        &[
            ("region", Value::Text("coil1".into())),
            ("type", ch("Stranded")),
            ("turns", i(1)),
            ("i_src", f(FnSpec::Const { v: I_LOOP })),
        ],
    );
    let w2 = b.add(
        "mag_winding",
        "Loop2",
        400.0,
        120.0,
        &[
            ("region", Value::Text("coil2".into())),
            ("type", ch("Stranded")),
            ("turns", i(1)),
            ("i_src", f(FnSpec::Const { v: I_LOOP })),
        ],
    );
    let mot = b.add(
        "mag_motion_link",
        "ForceLoop2",
        400.0,
        190.0,
        &[
            ("region", Value::Text("coil2".into())),
            ("air_regions", Value::Text("air".into())),
            ("motion", ch("Translation")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("force_method", ch("Virtual work")),
        ],
    );
    b.con(w1, "domain", dom, "domain");
    b.con(w2, "domain", dom, "domain");
    b.con(mot, "domain", dom, "domain");

    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    let res = run(&p, 0);

    let l11 = metric(&res, "DomAxi", "inductance L_11");
    let m12 = metric(&res, "DomAxi", "mutual inductance M_12");
    let l22 = metric(&res, "DomAxi", "inductance L_22");
    let w_stored = metric(&res, "DomAxi", "stored energy");
    let fz_vw = last(&res, "ForceLoop2", "force z");

    println!(
        "Axi component: M_12={:.4} nH (exact {:.4} nH, err {:.3}%), F_z={:.5} N (exact -{:.5} N, err {:.3}%)",
        m12 * 1e9,
        m_exact * 1e9,
        100.0 * rel(m12, m_exact),
        fz_vw,
        f_exact,
        100.0 * rel(fz_vw, -f_exact)
    );

    assert!(rel(m12, m_exact) < 0.01, "Axi M_12 = {:.4} nH vs {:.4} nH", m12 * 1e9, m_exact * 1e9);
    assert!(fz_vw < 0.0, "Parallel loops must attract: upper loop F_z = {fz_vw:.5} N");
    assert!(rel(fz_vw, -f_exact) < 0.01, "Axi virtual-work F_z = {fz_vw:.5} N vs -{f_exact:.5} N");
    assert!(rel(l11, l22) < 1e-3, "Identical loops symmetry: L_11={l11:.6e} vs L_22={l22:.6e}");
    let w_ind = 0.5 * (l11 + 2.0 * m12 + l22) * I_LOOP * I_LOOP;
    assert!(rel(w_stored, w_ind) < 1e-3, "Energy consistency: W={w_stored:.6e} J vs {w_ind:.6e} J");

    // 2. Direct `AxiModel` cross-check: inductance matrix, virtual work, and Maxwell Stress Tensor contour
    let regs = vec![
        (0, Region::new(&regions[0].features).unwrap()),
        (1, Region::new(&regions[1].features).unwrap()),
        (2, Region::new(&regions[2].features).unwrap()),
    ];
    let mesh = mesh_multiregion_2d(
        &regs,
        &MeshParams { shape: ElemShape::Tri6, size: 0.008, min_size: 0.001, growth: 1.3 },
        None,
    )
    .unwrap();
    let mut axi = AxiModel::new(mesh).unwrap();
    axi.set_region(0, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });
    axi.set_region(1, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });
    axi.set_region(2, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });

    // Extract outer boundary edges (excluding axis r = 0) for Kelvin far-field BC
    let mut edge_counts: HashMap<(u32, u32), (usize, [u32; 3])> = HashMap::new();
    for elem in &axi.elems {
        let local_edges = [(0usize, 1usize, 3usize), (1, 2, 4), (2, 0, 5)];
        for (a_i, b_i, m_i) in local_edges {
            let (u, v) = (elem[a_i] as u32, elem[b_i] as u32);
            let mid = if axi.is_tri6 { elem[m_i] as u32 } else { u32::MAX };
            let key = if u < v { (u, v) } else { (v, u) };
            let entry = edge_counts.entry(key).or_insert((0, [u, v, mid]));
            entry.0 += 1;
        }
    }
    let outer_edges: Vec<[u32; 3]> = edge_counts
        .into_values()
        .filter_map(|(cnt, ed)| {
            if cnt == 1 {
                let r0 = axi.nodes[ed[0] as usize][0];
                let r1 = axi.nodes[ed[1] as usize][0];
                (r0 > 1e-9 || r1 > 1e-9).then_some(ed)
            } else {
                None
            }
        })
        .collect();
    axi.add_bc(BcAxi::KelvinRobin { edges: outer_edges, z_center: 0.0, radius: None });
    axi.add_winding(WindingAxi { name: "Loop1".into(), arms: vec![(1, 1.0)], turns: 1.0, ..Default::default() });
    axi.add_winding(WindingAxi { name: "Loop2".into(), arms: vec![(2, 1.0)], turns: 1.0, ..Default::default() });
    axi.prepare().unwrap();

    let sol = axi.solve_static(&[I_LOOP, I_LOOP]).unwrap();
    let lmat = inductance_matrix_axi(&mut axi, &sol, false).unwrap();
    let fz_direct_vw = virtual_work_axi_fz(&axi, &sol, &[2]).unwrap();
    // CCW contour in the (r, z) half-plane enclosing coil2 centered at (0.10, +0.05)
    let contour = [[0.06, 0.0], [0.16, 0.0], [0.16, 0.12], [0.06, 0.12]];
    let fz_direct_mst = mst_polyline_axi(&axi, &sol, &contour, true, 16).unwrap().force[2];

    println!(
        "Direct AxiModel: M_12={:.4} nH, M_21={:.4} nH, Fz_VW={fz_direct_vw:.5} N, Fz_MST={fz_direct_mst:.5} N",
        lmat[0][1] * 1e9,
        lmat[1][0] * 1e9
    );
    assert!(rel(lmat[0][1], m_exact) < 0.01, "Direct Axi M_12={:.4} nH vs {:.4} nH", lmat[0][1] * 1e9, m_exact * 1e9);
    assert!(rel(lmat[0][1], lmat[1][0]) < 1e-6, "Reciprocity M_12 vs M_21");
    assert!(rel(fz_direct_vw, -f_exact) < 0.01, "Direct Axi VW Fz={fz_direct_vw:.5} N vs -{f_exact:.5} N");
    assert!(rel(fz_direct_mst, -f_exact) < 0.01, "Direct Axi MST Fz={fz_direct_mst:.5} N vs -{f_exact:.5} N");
}

fn edge_3d_project(air_bc: &str, box_side: f64, mesh_size: f64, i1: f64, i2: f64, with_motion: bool) -> Project {
    let t1 = Shape::Torus { center: [0.0, 0.0, -0.5 * D_GAP], axis: [0.0, 0.0, 1.0], major: A_LOOP, minor: 0.012 };
    let t2 = Shape::Torus { center: [0.0, 0.0, 0.5 * D_GAP], axis: [0.0, 0.0, 1.0], major: B_LOOP, minor: 0.012 };
    let air_box = Shape::Box { center: [0.0; 3], size: [box_side; 3], rot: [0.0; 3] };
    let regions = vec![
        inline_region(
            0,
            "air",
            "Air",
            vec![union(air_box), subtract(t1.clone()), subtract(t2.clone())],
            None,
            Some(false),
        ),
        inline_region(1, "coil1", "Copper", vec![union(t1)], Some(0.0), Some(false)),
        inline_region(2, "coil2", "Copper", vec![union(t2)], Some(0.0), Some(false)),
    ];

    let mut b = B::new("coax_loops_3d", "");
    let dom = b.add(
        "mag_domain_3d",
        "Dom3D",
        200.0,
        100.0,
        &[
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("formulation", ch("Magnetostatic")),
            ("gauge", ch("Regularized")),
            ("edge_linear", ch("CG + AMS")),
            ("elem", ch("Tet4")),
            ("size", n(mesh_size)),
            ("air_bc", ch(air_bc)),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w1 = b.add(
        "mag_winding",
        "Loop1",
        400.0,
        40.0,
        &[
            ("region", Value::Text("coil1".into())),
            ("type", ch("Stranded")),
            ("coil_shape", ch("Region / Mesh")),
            ("center", v3(0.0, 0.0, -0.5 * D_GAP)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("turns", i(1)),
            ("i_src", f(FnSpec::Const { v: i1 })),
        ],
    );
    let w2 = b.add(
        "mag_winding",
        "Loop2",
        400.0,
        110.0,
        &[
            ("region", Value::Text("coil2".into())),
            ("type", ch("Stranded")),
            ("coil_shape", ch("Region / Mesh")),
            ("center", v3(0.0, 0.0, 0.5 * D_GAP)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("turns", i(1)),
            ("i_src", f(FnSpec::Const { v: i2 })),
        ],
    );
    b.con(w1, "domain", dom, "domain");
    b.con(w2, "domain", dom, "domain");
    if with_motion {
        let mot = b.add(
            "mag_motion_link",
            "ForceLoop2",
            400.0,
            180.0,
            &[
                ("region", Value::Text("coil2".into())),
                ("air_regions", Value::Text("air".into())),
                ("motion", ch("Translation")),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("force_method", ch("Virtual work")),
            ],
        );
        b.con(mot, "domain", dom, "domain");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    p
}

#[test]
fn coaxial_loops_3d_mutual_and_biot_savart_force() {
    let m_exact = maxwell_mutual_inductance(A_LOOP, B_LOOP, D_GAP);
    let f_exact = maxwell_axial_force(A_LOOP, B_LOOP, D_GAP, I_LOOP, I_LOOP);

    // 1. 3D Biot-Savart `CircularLoop` (source kernel of `mag_domain_3d` Scalar potential):
    //    integrate mutual flux over Loop 2 disk and Lorentz force around Loop 2 rim.
    let loop1 = CircularLoop::new([0.0, 0.0, -0.5 * D_GAP], [0.0, 0.0, 1.0], A_LOOP, I_LOOP, 0.0).unwrap();
    let n_r = 256usize;
    let dr = B_LOOP / n_r as f64;
    let mut phi_21 = 0.0;
    for k in 0..n_r {
        let r = (k as f64 + 0.5) * dr;
        let h_vec = loop1.eval([r, 0.0, 0.5 * D_GAP]);
        phi_21 += MU0 * h_vec[2] * 2.0 * PI * r * dr;
    }
    let m_bs = phi_21 / I_LOOP;
    // Lorentz force on Loop 2 carrying +I_LOOP in +phi direction: F_z = I_2 * (dl x B)_z = -2*pi*b*I_2*B_r
    let h_rim = loop1.eval([B_LOOP, 0.0, 0.5 * D_GAP]);
    let fz_bs = -2.0 * PI * B_LOOP * I_LOOP * (MU0 * h_rim[0]);
    println!(
        "3D Biot-Savart: M_12={:.4} nH (exact {:.4} nH), F_z={fz_bs:.6} N (exact -{f_exact:.6} N)",
        m_bs * 1e9,
        m_exact * 1e9
    );
    assert!(rel(m_bs, m_exact) < 1e-3, "3D Biot-Savart M_12={:.4} nH vs {:.4} nH", m_bs * 1e9, m_exact * 1e9);
    assert!(rel(fz_bs, -f_exact) < 1e-3, "3D Biot-Savart F_z={fz_bs:.6} N vs -{f_exact:.6} N");

    // 2. 3D Edge-element H(curl) FEM (`mag_domain_3d`, CG + AMS): complementary PEC (Dirichlet,
    //    lower bound) and PMC (Natural/Neumann, upper bound) outer boundaries on a 0.64 m air cube.
    let r_dir = run(&edge_3d_project("Dirichlet (grounded)", 0.64, 0.050, I_LOOP, 0.0, false), 0);
    let r_neu = run(&edge_3d_project("Natural (Neumann)", 0.64, 0.050, I_LOOP, 0.0, false), 0);
    let m_dir = last(&r_dir, "Loop2", "flux linkage Ψ") / I_LOOP;
    let m_neu = last(&r_neu, "Loop2", "flux linkage Ψ") / I_LOOP;
    let m_mid = 0.5 * (m_dir + m_neu);
    println!(
        "3D Edge FEM (0.64 m cube, h=50 mm): M_dir={:.3} nH, M_neu={:.3} nH, mid={:.3} nH (exact {:.3} nH, err {:.2}%)",
        m_dir * 1e9,
        m_neu * 1e9,
        m_mid * 1e9,
        m_exact * 1e9,
        100.0 * rel(m_mid, m_exact)
    );
    assert!(
        m_dir < m_exact && m_exact < m_neu,
        "PEC/PMC complementary bounds must bracket free-space M: M_dir={:.3} nH, M_exact={:.3} nH, M_neu={:.3} nH",
        m_dir * 1e9,
        m_exact * 1e9,
        m_neu * 1e9
    );
    // 3 % 3D tolerance covers Tet4 discretization and finite minor-radius (12 mm) 1/r current profile
    assert!(
        rel(m_mid, m_exact) < 0.03,
        "3D Edge FEM midpoint M_12 = {:.3} nH vs exact {:.3} nH (rel {:.3e})",
        m_mid * 1e9,
        m_exact * 1e9,
        rel(m_mid, m_exact)
    );
}

#[test]
fn coaxial_loops_3d_edge_force_motion_link() {
    let f_exact = maxwell_axial_force(A_LOOP, B_LOOP, D_GAP, I_LOOP, I_LOOP);
    let r = run(&edge_3d_project("Dirichlet (grounded)", 0.56, 0.045, I_LOOP, I_LOOP, true), 0);
    let fz = last(&r, "ForceLoop2", "force z");
    println!("3D Edge motion link: F_z = {fz:.5} N (exact -{f_exact:.5} N, err {:.2}%)", 100.0 * rel(fz, -f_exact));
    assert!(fz < 0.0, "Parallel loops must attract: upper loop F_z = {fz:.5} N");
    assert!(
        rel(fz, -f_exact) < 0.03,
        "3D Edge motion link F_z = {fz:.5} N vs Maxwell -{f_exact:.5} N (rel {:.3e})",
        rel(fz, -f_exact)
    );
}
