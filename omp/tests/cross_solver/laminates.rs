//! Cross-solver comparisons for laminated composite plates, shells, CLT flexibility matrices,
//! ply failure criteria, and composite cylinder buckling against Ansys Mechanical APDL 2026 R1
//! (VM82) and COMSOL Multiphysics 6.4 (`sme.failure_prediction_in_a_layered_shell`,
//! `compmat.laminated_shell_material_characteristics`, `compmat.composite_cylinder_buckling`).
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM82 (Simply supported `[0/90/90/0]` laminated plate under pressure):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM82.html
//! - COMSOL Multiphysics 6.4:
//!   - `sme.failure_prediction_in_a_layered_shell`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.failure_prediction_in_a_layered_shell/models.sme.failure_prediction_in_a_layered_shell.pdf
//!   - `compmat.laminated_shell_material_characteristics`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.compmat.laminated_shell_material_characteristics/models.compmat.laminated_shell_material_characteristics.pdf
//!   - `compmat.composite_cylinder_buckling`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.compmat.composite_cylinder_buckling/models.compmat.composite_cylinder_buckling.pdf
//! - COMSOL Multiphysics 6.2 Application Library model `laminated_shell_material_characteristics`,
//!   stored solution evaluated with COMSOL 6.2.0.339 on 2026-12-17; the same model is published at
//!   https://www.comsol.com/model/67691 (model saved with 6.2.0.260). The stored extensional and
//!   bending flexibility and stiffness matrices of the eight-ply laminate are compared in full.
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): COMSOL
//!   `composite_cylinder_buckling` 116 s / 20 GB (56,976 DOFs, 2x EPYC 7301, 16 cores);
//!   `failure_prediction_in_a_layered_shell` 3.2 s; `laminated_shell_material_characteristics`
//!   12.0 s; MAPDL VM82 none published; the 6.2 stored solution has no run time.
//!
//! Note on failure criteria:
//! `omp::comp::evaluate_ply_failure` evaluates Tsai-Wu, Tsai-Hill, Hashin 2D, Puck 2D, Max Stress,
//! and Max Strain. Hoffman's criterion (`0.8814` in COMSOL) is archived in `data/laminates.json`
//! and differs from Tsai-Wu only by fixing `F_12 = -1 / (2 * Xt * Xc)`.

use crate::common::*;
use omp::comp::{LaminateLayup, PlasticityKind, PlyLayer, PlyMaterial, compute_abd, evaluate_ply_failure, solve_clt};
use serde::Deserialize;
use std::f64::consts::TAU;

#[derive(Deserialize)]
struct Vm82Ref {
    target_deflection_m: f64,
    mapdl_shell181_m: f64,
}

#[derive(Deserialize)]
struct PlyStressRef {
    ply: usize,
    angle_deg: f64,
    s11: f64,
    s22: f64,
    s12: f64,
}

#[derive(Deserialize)]
struct FailureIndicesRef {
    tsai_wu_comsol: f64,
    tsai_hill_comsol: f64,
}

#[derive(Deserialize)]
struct FailureCaseRef {
    ply_stresses_mpa: Vec<PlyStressRef>,
    ply1_failure_indices: FailureIndicesRef,
}

#[derive(Deserialize)]
struct FlexRef {
    a11: f64,
    a12: f64,
    a22: f64,
    a66: f64,
}

/// Matrices evaluated from the stored COMSOL 6.2 solution of the eight-ply laminate (SI units).
#[derive(Deserialize)]
struct Comsol62Laminate {
    extensional_flexibility_m_per_n: [[f64; 3]; 3],
    bending_flexibility_per_n_m: [[f64; 3]; 3],
    extensional_stiffness_n_per_m: [[f64; 3]; 3],
    bending_stiffness_n_m: [[f64; 3]; 3],
}

#[derive(Deserialize)]
struct CharCaseRef {
    flexibility_m_per_n: FlexRef,
    comsol62_stored_solution: Comsol62Laminate,
}

#[derive(Deserialize)]
struct CylLayups {
    #[serde(rename = "[90/0/90/0]s")]
    cross_ply: f64,
    #[serde(rename = "[45/45/45/45]as")]
    antisym_angle: f64,
}

#[derive(Deserialize)]
struct CylBucklingRef {
    layups_kn: CylLayups,
}

#[derive(Deserialize)]
struct LaminatesDataset {
    case: String,
    date_read: String,
    performance: String,
    vm82_simply_supported_laminate: Vm82Ref,
    comsol_composite_cylinder_buckling: CylBucklingRef,
    comsol_failure_prediction_layered_shell: FailureCaseRef,
    comsol_laminated_shell_characteristics: CharCaseRef,
}

fn load_dataset() -> LaminatesDataset {
    let d: LaminatesDataset =
        serde_json::from_str(include_str!("data/laminates.json")).expect("parse laminates.json");
    assert_eq!(d.case, "laminates");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

fn make_ply_mat(e1: f64, e2: f64, g12: f64, nu12: f64, xt: f64, xc: f64, yt: f64, yc: f64, s12: f64) -> PlyMaterial {
    PlyMaterial {
        name: "laminate_ply".into(),
        e1,
        e2,
        g12,
        g13: g12,
        g23: g12,
        nu12,
        rho: 1700.0,
        xt,
        xc,
        yt,
        yc,
        s12,
        s23: Some(s12),
        yield_stress: None,
        hardening_modulus: None,
        plasticity_kind: PlasticityKind::None,
    }
}

/// Eight-ply `[0/60/-60/0]s` laminate of the COMSOL laminated-shell characteristics model:
/// ply t = 0.1 mm, E1 = 213 GPa, E2 = 8.2 GPa, G12 = 3.2 GPa, nu12 = 0.3.
fn eight_ply_laminate() -> LaminateLayup {
    let mat = make_ply_mat(213.0e9, 8.2e9, 3.2e9, 0.3, 1e9, 1e9, 50e6, 200e6, 50e6);
    let layers: Vec<PlyLayer> = [0.0, 60.0, -60.0, 0.0]
        .iter()
        .map(|&ang| PlyLayer { thickness: 1.0e-4, angle_deg: ang, material: mat.clone() })
        .collect();
    LaminateLayup { layers, symmetric: true, offset: 0.0 }
}

/// Upper-left (`r0 = 0`) or lower-right (`r0 = 3`) 3x3 block of a 6x6 laminate matrix.
fn block3(m: &[[f64; 6]; 6], r0: usize) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = m[r0 + i][r0 + j];
        }
    }
    out
}

/// Compares every entry of two 3x3 matrices against `rel_tol` times the largest reference entry,
/// so that the zero in-plane coupling terms of a balanced laminate are checked too.
fn assert_matrix_close(got: &[[f64; 3]; 3], exp: &[[f64; 3]; 3], rel_tol: f64, label: &str) {
    let scale = exp.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    for i in 0..3 {
        for j in 0..3 {
            let err = (got[i][j] - exp[i][j]).abs();
            assert!(
                got[i][j].is_finite() && err <= rel_tol * scale,
                "{label}[{i}][{j}]: got = {:.12e}, expected = {:.12e}, err / max|entry| = {:.3e} > {rel_tol:.1e}",
                got[i][j],
                exp[i][j],
                err / scale,
            );
        }
    }
}

#[test]
fn vm82_simply_supported_cross_ply_laminate_matches_mapdl() {
    let ds = load_dataset();
    // VM82: a = 10 m, [0/90/90/0] of 0.025 m plies (h = 0.1 m), E1 = 25e6, E2 = 1e6,
    // G12 = 0.5e6, nu12 = 0.25, uniform pressure p = 1.0 N/m^2, simply supported all 4 edges.
    let a = 10.0;
    let layup = "[0/90]s custom:25e6:1e6:0.5e6:0.25:1000 0.025";

    let run_plate = |h_el: f64| -> f64 {
        let mut bld = B::new("VM82 laminate plate", "");
        let sh = bld.add(
            "fe_shell",
            "Plate",
            300.0,
            100.0,
            &[
                ("element", ch("Reissner shell (4-node)")),
                ("size", n(h_el)),
                ("min_size", n(h_el)),
                ("layup", Value::Text(layup.into())),
                ("gravity", b(false)),
            ],
        );
        let edges = fe::Area {
            name: "edges".into(),
            sel: vec![
                fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
                fe::Selector::Plane { point: [a, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
                fe::Selector::Plane { point: [0.0; 3], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
                fe::Selector::Plane { point: [0.0, a, 0.0], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
            ],
            surface_only: true,
        };
        bld.set_fe(
            sh,
            shell(
                vec![union(Shape::Rect { center: [0.5 * a, 0.5 * a], size: [a, a], angle: 0.0 })],
                vec![edges, all_area("surface"), near_area("center", [0.5 * a, 0.5 * a, 0.0])],
            ),
        );
        let prm: Vec<(&str, Value)> =
            [("cx", b(true)), ("cy", b(true)), ("cz", b(true)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))]
                .into();
        let sup = bld.add("fixed_support", "SS", 100.0, 100.0, &prm);
        bld.con(sup, "to", sh, "edges");
        let pr = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(1.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(pr, "surface", sh, "surface");
        let mut prj = bld.p;
        static_study(&mut prj);
        prj.study.static_nonlinear = false;
        let r = run(&prj, 0);
        last(&r, "Plate", "center displacement z").abs()
    };

    let w_coarse = run_plate(1.25); // 8x8
    let w_fine = run_plate(0.625); // 16x16
    assert_rel_close(w_fine, ds.vm82_simply_supported_laminate.mapdl_shell181_m, 0.025, "VM82 16x16 vs MAPDL SHELL181 0.0683 m");
    assert_rel_close(w_fine, ds.vm82_simply_supported_laminate.target_deflection_m, 0.025, "VM82 16x16 vs target 0.0683 m");
    assert!(
        rel(w_fine, ds.vm82_simply_supported_laminate.target_deflection_m)
            <= rel(w_coarse, ds.vm82_simply_supported_laminate.target_deflection_m) + 0.005,
        "VM82 refinement: 8x8={w_coarse:.5}, 16x16={w_fine:.5} m"
    );
}

#[test]
fn comsol_layered_shell_ply_stresses_and_failure_indices_match() {
    let ds = load_dataset();
    // 4-ply unsymmetric [90/-45/45/0], ply_t = 0.05 mm, side = 10 mm, edge force F = 15 N -> Nx = 1500 N/m.
    let mat = make_ply_mat(207.0e9, 7.6e9, 5.0e9, 0.3, 500.0e6, 350.0e6, 5.0e6, 75.0e6, 35.0e6);
    let layers: Vec<PlyLayer> = [90.0, -45.0, 45.0, 0.0]
        .iter()
        .map(|&ang| PlyLayer { thickness: 5.0e-5, angle_deg: ang, material: mat.clone() })
        .collect();
    let layup = LaminateLayup { layers, symmetric: false, offset: 0.0 };
    let abd = compute_abd(&layup).expect("compute ABD");
    let clt = solve_clt(&abd, [1500.0, 0.0, 0.0], [0.0, 0.0, 0.0]).expect("solve CLT");

    for (ply_state, pref) in clt.plies.iter().zip(&ds.comsol_failure_prediction_layered_shell.ply_stresses_mpa) {
        assert!((ply_state.angle_deg - pref.angle_deg).abs() < 1e-9);
        // Midplane of each ply = average of bottom and top stations (matches COMSOL Table 8).
        let s11 = 0.5 * (ply_state.bottom.stress_12[0] + ply_state.top.stress_12[0]) / 1.0e6;
        let s22 = 0.5 * (ply_state.bottom.stress_12[1] + ply_state.top.stress_12[1]) / 1.0e6;
        let s12 = 0.5 * (ply_state.bottom.stress_12[2] + ply_state.top.stress_12[2]) / 1.0e6;
        assert!((s11 - pref.s11).abs() < 0.03, "ply {} s11={s11:.4} vs COMSOL {}", pref.ply, pref.s11);
        assert!((s22 - pref.s22).abs() < 0.02, "ply {} s22={s22:.4} vs COMSOL {}", pref.ply, pref.s22);
        assert!((s12 - pref.s12).abs() < 0.02, "ply {} s12={s12:.4} vs COMSOL {}", pref.ply, pref.s12);
    }

    // Ply 1 (90 deg) midplane stress failure indices against COMSOL Table 9 / NAFEMS.
    let p1 = &clt.plies[0];
    let s_mid = [
        0.5 * (p1.bottom.stress_12[0] + p1.top.stress_12[0]),
        0.5 * (p1.bottom.stress_12[1] + p1.top.stress_12[1]),
        0.5 * (p1.bottom.stress_12[2] + p1.top.stress_12[2]),
    ];
    let e_mid = [
        0.5 * (p1.bottom.strain_12[0] + p1.top.strain_12[0]),
        0.5 * (p1.bottom.strain_12[1] + p1.top.strain_12[1]),
        0.5 * (p1.bottom.strain_12[2] + p1.top.strain_12[2]),
    ];
    let rep = evaluate_ply_failure(s_mid, e_mid, &mat);
    let fi_ref = &ds.comsol_failure_prediction_layered_shell.ply1_failure_indices;
    assert_rel_close(rep.tsai_wu.fi, fi_ref.tsai_wu_comsol, 0.005, "Ply 1 Tsai-Wu FI vs COMSOL 0.8841");
    assert_rel_close(rep.tsai_hill.fi, fi_ref.tsai_hill_comsol, 0.005, "Ply 1 Tsai-Hill FI vs COMSOL 0.7796");
}

#[test]
fn comsol_eight_ply_laminate_flexibility_matrix_matches() {
    let ds = load_dataset();
    let layup = eight_ply_laminate();
    let abd = compute_abd(&layup).expect("compute 8-ply ABD");

    let fref = &ds.comsol_laminated_shell_characteristics.flexibility_m_per_n;
    assert_rel_close(abd.compliance[0][0], fref.a11, 0.002, "8-ply flexibility a11 vs COMSOL 1.131e-8");
    assert_rel_close(abd.compliance[0][1], fref.a12, 0.002, "8-ply flexibility a12 vs COMSOL -3.697e-9");
    assert_rel_close(abd.compliance[1][1], fref.a22, 0.002, "8-ply flexibility a22 vs COMSOL 2.010e-8");
    assert_rel_close(abd.compliance[2][2], fref.a66, 0.002, "8-ply flexibility a66 vs COMSOL 5.593e-8");
}

#[test]
fn comsol62_eight_ply_laminate_full_matrices_agree_with_stored_solution() {
    let ds = load_dataset();
    let s = &ds.comsol_laminated_shell_characteristics.comsol62_stored_solution;
    let layup = eight_ply_laminate();
    let abd = compute_abd(&layup).expect("compute 8-ply ABD");

    // Both codes evaluate the same closed-form classical laminate theory (reduced stiffness Q,
    // rotated Q-bar, A = sum Q-bar t, D = sum Q-bar (z2^3 - z1^3) / 3 for the layup
    // [0/60/-60/0]s stacked bottom to top), so the only difference is floating-point round-off in
    // the 3x3 sums and inversions (condition number of A and D below 1e2). 1e-8 of the largest
    // matrix entry bounds that round-off with a wide margin, and it also checks the entries that
    // COMSOL stores as exact or round-off zeros (A13, A23, a13, a23).
    let tol = 1e-8;
    assert_matrix_close(&abd.a, &s.extensional_stiffness_n_per_m, tol, "A (N/m)");
    assert_matrix_close(&abd.d, &s.bending_stiffness_n_m, tol, "D (N m)");
    assert_matrix_close(&block3(&abd.compliance, 0), &s.extensional_flexibility_m_per_n, tol, "a (m/N)");
    assert_matrix_close(&block3(&abd.compliance, 3), &s.bending_flexibility_per_n_m, tol, "d (1/(N m))");

    // The layup is symmetric about the mid-plane: the bending-extension coupling B vanishes (COMSOL
    // stores exactly 0). Its round-off scale is A * h * 1e-16 ~ 1e-11 N; allow 1e-9 of A * h.
    let b_scale = abd.a.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())) * abd.total_thickness;
    for (i, row) in abd.b.iter().enumerate() {
        for (j, &bij) in row.iter().enumerate() {
            assert!(bij.abs() <= 1e-9 * b_scale, "B[{i}][{j}] = {bij:.3e} N should vanish for a symmetric layup");
        }
    }
}

#[test]
fn comsol_composite_cylinder_buckling_layup_ranking_and_loads_match() {
    let ds = load_dataset();
    // Composite cylinder R = 0.15 m, L = 0.40 m, 8 plies of 0.125 mm CFRP (E1=134 GPa, E2=9.2 GPa,
    // G12=4.8 GPa, nu12=0.28, rho=1700). Bottom clamped, top u_x=u_y=rot=0 (free only in z),
    // axial compressive load 1000 N along -z.
    // Every triangle edge 0->1 is aligned with +z so 0 deg fiber orientation is axial.
    let (r_cyl, l_cyl) = (0.15f64, 0.40f64);
    // 32x48 alternating-diagonal BST mesh: resolves the short-wavelength [45_4/-45_4] helical/axisymmetric
    // buckling mode and eliminates diagonal directional bias against +-45 deg fibers while keeping edge
    // 0->1 strictly axial (+z / -z) and triangle normals consistently inward.
    let (nz, ntheta) = (32usize, 48usize);
    let obj = std::env::temp_dir()
        .join(format!("omp_xs_comp_cyl_{}.obj", std::process::id()))
        .to_string_lossy()
        .to_string();

    let mut verts = Vec::new();
    for iz in 0..=nz {
        let z = l_cyl * iz as f64 / nz as f64;
        for it in 0..ntheta {
            let th = TAU * it as f64 / ntheta as f64;
            verts.push([r_cyl * th.cos(), r_cyl * th.sin(), z]);
        }
    }
    let vid = |iz: usize, it: usize| iz * ntheta + (it % ntheta) + 1;
    let mut tris = Vec::new();
    for iz in 0..nz {
        for it in 0..ntheta {
            let (v00, v10, v11, v01) = (vid(iz, it), vid(iz + 1, it), vid(iz + 1, it + 1), vid(iz, it + 1));
            // Alternate diagonals in checkerboard pattern so neither +45 nor -45 plies align with a
            // biased mesh diagonal; edge 0->1 stays strictly axial (+z or -z) with consistent normal.
            if (iz + it) % 2 == 1 {
                tris.push([v00, v10, v01]);
                tris.push([v11, v01, v10]);
            } else {
                tris.push([v00, v10, v11]);
                tris.push([v11, v01, v00]);
            }
        }
    }
    let mut s = String::new();
    for p in &verts {
        s += &format!("v {:.15e} {:.15e} {:.15e}\n", p[0], p[1], p[2]);
    }
    for t in &tris {
        s += &format!("f {} {} {}\n", t[0], t[1], t[2]);
    }
    std::fs::write(&obj, s).expect("write composite cylinder obj");

    let run_cyl = |layup: &str| -> f64 {
        let mut bld = B::new("Composite cylinder buckling", "");
        let sh = bld.add(
            "fe_shell",
            "Cylinder",
            300.0,
            100.0,
            &[
                ("element", ch("BST thin shell (triangle)")),
                ("size", n(1e6)),
                ("min_size", n(1e6)),
                ("layup", Value::Text(layup.into())),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            sh,
            FePart {
                dim: PartDim::Shell,
                features: vec![u(Shape::ShellMesh { path: obj.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("bot", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    plane_area("top", [0.0, 0.0, l_cyl], [0.0, 0.0, 1.0]),
                ],
            },
        );
        bld.fix(sh, "bot", 100.0, 60.0);
        let top_prm: Vec<(&str, Value)> =
            [("cx", b(true)), ("cy", b(true)), ("cz", b(false)), ("crx", b(true)), ("cry", b(true)), ("crz", b(true))]
                .into();
        let top_bc = bld.add("fixed_support", "TopGuide", 100.0, 140.0, &top_prm);
        bld.con(top_bc, "to", sh, "top");
        let ld = bld.add("force", "AxialLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -1000.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(ld, "to", sh, "top");

        let mut prj = bld.p;
        prj.study.kind = StudyKind::Buckling;
        prj.study.gravity = [0.0; 3];
        prj.study.n_modes = 2;
        let r = run(&prj, 0);
        assert!(!r.modes.is_empty(), "composite cylinder returned no buckling modes");
        r.modes[0].freq // load factor * 1 kN = P_cr [kN]
    };

    let p_cross = run_cyl("[90/0/90/0]s custom:134e9:9.2e9:4.8e9:0.28:1700 0.125 mm");
    let p_anti = run_cyl("[45/45/45/45/-45/-45/-45/-45] custom:134e9:9.2e9:4.8e9:0.28:1700 0.125 mm");
    let _ = std::fs::remove_file(&obj);

    // Verify stacking-sequence ranking ([90/0/90/0]s stiffer than [45_4/-45_4]) and agreement within
    // 18% (coarse 24x12 BST triangular mesh vs COMSOL's 56,976-DOF fine FSDT shell mesh).
    assert!(p_cross > p_anti, "expected [90/0/90/0]s ({p_cross:.2} kN) > [45_4/-45_4] ({p_anti:.2} kN)");
    assert_rel_close(p_cross, ds.comsol_composite_cylinder_buckling.layups_kn.cross_ply, 0.18, "[90/0/90/0]s P_cr vs COMSOL 92.13 kN");
    assert_rel_close(p_anti, ds.comsol_composite_cylinder_buckling.layups_kn.antisym_angle, 0.18, "[45_4/-45_4] P_cr vs COMSOL 64.50 kN");
}
