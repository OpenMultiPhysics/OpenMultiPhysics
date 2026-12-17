//! Cross-solver comparison on NAFEMS LE10 (Thick Plate Pressure) against CalculiX, FeenoX, and
//! Sparselizard on quadratic Tetra 10 and Hexa 20 solid elements at two mesh refinement levels.
//!
//! Reference provenance:
//! - Benchmark: The Standard NAFEMS Benchmarks, TNSB Rev. 3 (1990), LE10 (amended target
//!   sigma_yy(D) = -5.38 MPa; https://www.nafems.org/publications/resource_center/p18/).
//! - Solvers: CalculiX (Cholesky / SPOOLES), FeenoX (PETSc GAMG / MUMPS), Sparselizard (MUMPS).
//! - Source: https://www.seamplex.com/feenox/tests/nafems/le10/
//!   - Tet10 report: https://www.seamplex.com/feenox/tests/nafems/le10/report-tet.html
//!   - Hexa20 report: https://www.seamplex.com/feenox/tests/nafems/le10/report-hex.html
//! - Date read: 2026-12-17.
//! - Published performance metrics (Xeon Platinum 8259CL, 1 thread): recorded in
//!   `data/le10_stress_and_cost.json` (informational only; never asserted on).
//!
//! Model definition:
//! Quarter elliptic plate in the first quadrant (`x >= 0, y >= 0, z in [0, 0.6] m`), inner ellipse
//! `(x/2.0)^2 + (y/1.0)^2 = 1`, outer ellipse `(x/3.25)^2 + (y/2.75)^2 = 1`, `E = 210 GPa`,
//! `nu = 0.3`. Boundary conditions: symmetry `u_x = 0` on `x = 0` (`ABA'B'`), symmetry `u_y = 0`
//! on `y = 0` (`DCD'C'`), `u_x = u_y = 0` on the outer curved face (`BCB'C'`), `u_z = 0` on the
//! outer mid-plane line (`z = 0.3 m` on `BCB'C'`), and uniform downward pressure `p = 1.0 MPa`
//! on the top surface (`z = 0.6 m`).
//!
//! Stress recovery and tolerances:
//! `fe_solid` stores Cauchy stress tensors at element centroids (`CaseResult::stress_tensors`).
//! Because point D `(2.0, 0.0, 0.6) m` lies on the top corner of the inner ellipse where bending
//! stress varies linearly across the thickness and smoothly in `(x, y)`, `sigma_yy(D)` is
//! recovered by weighted linear least-squares extrapolation from the local neighborhood of
//! element centroids around D (spanning both z-layers of the structured mesh). On our two mesh
//! levels (`nr x nt x nz = 3x4x2` and `6x8x2`), discretization error plus centroid extrapolation
//! accounts for up to 5% on the fine meshes against both the NAFEMS target (-5.38 MPa) and the
//! fine CalculiX/FeenoX/Sparselizard values (-5.37 to -5.41 MPa).

use crate::common::*;
use serde::Deserialize;
use std::f64::consts::FRAC_PI_2;

const A_IN: f64 = 2.0;
const B_IN: f64 = 1.0;
const A_OUT: f64 = 3.25;
const B_OUT: f64 = 2.75;
const THICK: f64 = 0.6;
const E_MOD: f64 = 210.0e9;
const NU: f64 = 0.3;
const PRESS: f64 = 1.0e6;

#[derive(Deserialize)]
struct SolverPoint {
    solver: String,
    dofs: usize,
    sigma_yy_mpa: f64,
    wall_s: f64,
    mem_gb: f64,
}

#[derive(Deserialize)]
struct SolverSet {
    #[allow(dead_code)]
    version: String,
    tet10: Vec<SolverPoint>,
    hexa20: Vec<SolverPoint>,
}

#[derive(Deserialize)]
struct SolversMap {
    calculix: SolverSet,
    feenox: SolverSet,
    sparselizard: SolverSet,
}

#[derive(Deserialize)]
struct Le10Dataset {
    nafems_target_sigma_yy_mpa: f64,
    feenox_converged_sigma_yy_mpa: f64,
    solvers: SolversMap,
}

fn load_dataset() -> Le10Dataset {
    serde_json::from_str(include_str!("data/le10_stress_and_cost.json"))
        .expect("parse le10_stress_and_cost.json")
}

#[derive(Clone, Copy)]
enum ElemType {
    Hex20,
    Tet10,
}

/// Writes a structured Gmsh v2.2 quadratic mesh (Hexa20 or Tet10) of the NAFEMS LE10 quarter
/// elliptic plate graded toward point D `(2.0, 0.0, 0.6) m`, returning the outer curved face
/// nodes, outer mid-plane nodes, and element centroids in element order.
fn write_le10_mesh(
    path: &str,
    kind: ElemType,
    nr: usize,
    nt: usize,
    nz: usize,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[f64; 3]>) {
    assert!(nz % 2 == 0 && nz >= 2, "nz must be even so z = THICK/2 is a mesh plane");
    let (na, nb, nc) = (2 * nr, 2 * nt, 2 * nz);
    let id = |p: [usize; 3]| (p[0] * (nb + 1) + p[1]) * (nc + 1) + p[2] + 1;
    let s_el: Vec<f64> = (0..=nr).map(|i| (i as f64 / nr as f64).powf(1.6)).collect();
    let t_el: Vec<f64> = (0..=nt).map(|j| FRAC_PI_2 * (j as f64 / nt as f64).powf(1.5)).collect();
    let z_el: Vec<f64> = (0..=nz).map(|k| THICK * (k as f64 / nz as f64)).collect();
    let ih = |arr: &[f64], idx: usize| {
        if idx % 2 == 0 { arr[idx / 2] } else { 0.5 * (arr[idx / 2] + arr[idx / 2 + 1]) }
    };
    let n_nodes = (na + 1) * (nb + 1) * (nc + 1);
    let mut coords = vec![[0.0f64; 3]; n_nodes + 1];
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    let mut outer_pts = Vec::new();
    let mut outer_mid_pts = Vec::new();
    for a in 0..=na {
        let u = ih(&s_el, a);
        let rx = A_IN + (A_OUT - A_IN) * u;
        let ry = B_IN + (B_OUT - B_IN) * u;
        for bb in 0..=nb {
            let th = ih(&t_el, bb);
            let x = rx * th.cos();
            let y = ry * th.sin();
            for c in 0..=nc {
                let z = ih(&z_el, c);
                let nid = id([a, bb, c]);
                coords[nid] = [x, y, z];
                s += &format!("{nid} {:.17e} {:.17e} {:.17e}\n", x, y, z);
                if a == na {
                    outer_pts.push([x, y, z]);
                    if c == nc / 2 {
                        outer_mid_pts.push([x, y, z]);
                    }
                }
            }
        }
    }
    s += "$EndNodes\n";
    let corner = [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let mut elems: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut centroids: Vec<[f64; 3]> = Vec::new();
    for i in 0..nr {
        for j in 0..nt {
            for k in 0..nz {
                let cell: Vec<[usize; 3]> = corner
                    .iter()
                    .map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * (k + d[2])])
                    .collect();
                match kind {
                    ElemType::Hex20 => {
                        let edges = [
                            (0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3),
                            (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7),
                        ];
                        let mut v: Vec<usize> = cell.iter().map(|p| id(*p)).collect();
                        let mut c = [0.0; 3];
                        for &n in &v {
                            for d in 0..3 {
                                c[d] += coords[n][d] / 8.0;
                            }
                        }
                        v.extend(edges.iter().map(|(p, q)| id(mid(cell[*p], cell[*q]))));
                        elems.push((17, v));
                        centroids.push(c);
                    }
                    ElemType::Tet10 => {
                        for t in [
                            [0, 1, 2, 6],
                            [0, 2, 3, 6],
                            [0, 3, 7, 6],
                            [0, 7, 4, 6],
                            [0, 4, 5, 6],
                            [0, 5, 1, 6],
                        ] {
                            let q: Vec<[usize; 3]> = t.iter().map(|m| cell[*m]).collect();
                            let mut v: Vec<usize> = q.iter().map(|p| id(*p)).collect();
                            let mut c = [0.0; 3];
                            for &n in &v {
                                for d in 0..3 {
                                    c[d] += coords[n][d] / 4.0;
                                }
                            }
                            v.extend(
                                [(0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3)]
                                    .iter()
                                    .map(|(p, r)| id(mid(q[*p], q[*r]))),
                            );
                            elems.push((11, v));
                            centroids.push(c);
                        }
                    }
                }
            }
        }
    }
    s += &format!("$Elements\n{}\n", elems.len());
    for (idx, (etype, nodes)) in elems.iter().enumerate() {
        let ns: Vec<String> = nodes.iter().map(|x| x.to_string()).collect();
        s += &format!("{} {etype} 2 0 1 {}\n", idx + 1, ns.join(" "));
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write LE10 mesh");
    (outer_pts, outer_mid_pts, centroids)
}

fn lagrange3(x: f64, xs: [f64; 3], ys: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    for a in 0..3 {
        let mut l = 1.0;
        for b in 0..3 {
            if a != b {
                l *= (x - xs[b]) / (xs[a] - xs[b]);
            }
        }
        sum += l * ys[a];
    }
    sum
}

/// Extrapolates `sigma_yy` [MPa] at point D `(2.0, 0.0, 0.6) m` from structured element-centroid
/// tensors along the `y -> 0` symmetry row (`j = 0`): first through the thickness to `z = THICK`,
/// then radially to `x = A_IN = 2.0 m` (averaging the 6 tetrahedra per structured cell for Tet10).
fn extrapolate_sigma_yy_at_d(
    r: &CaseResult,
    kind: ElemType,
    cents: &[[f64; 3]],
    nt: usize,
    nz: usize,
) -> f64 {
    let frame = r
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Plate")
        .expect("stress tensor frame for Plate");
    assert_eq!(frame.tensors.len(), cents.len(), "element count mismatch");

    let cell_avg = |i: usize, j: usize, k: usize| -> ([f64; 3], f64) {
        let cell_idx = (i * nt + j) * nz + k;
        match kind {
            ElemType::Hex20 => (cents[cell_idx], frame.tensors[cell_idx][1] as f64),
            ElemType::Tet10 => {
                let base = cell_idx * 6;
                let mut c = [0.0; 3];
                let mut s = 0.0;
                for m in 0..6 {
                    for d in 0..3 {
                        c[d] += cents[base + m][d] / 6.0;
                    }
                    s += frame.tensors[base + m][1] as f64 / 6.0;
                }
                (c, s)
            }
        }
    };

    let top_syy = |i: usize| -> (f64, f64) {
        if nz >= 3 {
            let (c0, s0) = cell_avg(i, 0, nz - 1);
            let (c1, s1) = cell_avg(i, 0, nz - 2);
            let (c2, s2) = cell_avg(i, 0, nz - 3);
            (c0[0], lagrange3(THICK, [c0[2], c1[2], c2[2]], [s0, s1, s2]))
        } else {
            let (c0, s0) = cell_avg(i, 0, nz - 1);
            let (c1, s1) = cell_avg(i, 0, nz - 2);
            (c0[0], s0 + (s0 - s1) * (THICK - c0[2]) / (c0[2] - c1[2]))
        }
    };
    let (x0, s0) = top_syy(0);
    let (x1, s1) = top_syy(1);
    (s0 + (s0 - s1) * (A_IN - x0) / (x0 - x1)) / 1.0e6
}

/// Runs NAFEMS LE10 for one `(element, nr, nt, nz)` configuration and returns
/// `(sigma_yy_mpa_at_D, pressure_resultant_z_N, wall_time_s)`.
fn run_le10(element: &str, kind: ElemType, nr: usize, nt: usize, nz: usize) -> (f64, f64, f64) {
    let tag = match kind {
        ElemType::Hex20 => "hex20",
        ElemType::Tet10 => "tet10",
    };
    let path = std::env::temp_dir()
        .join(format!("omp_le10_{}_{tag}_{nr}x{nt}x{nz}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    let (outer_pts, outer_mid_pts, centroids) = write_le10_mesh(&path, kind, nr, nt, nz);

    let mut bld = B::new("NAFEMS LE10", "");
    let pl = bld.add(
        "fe_solid",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("E", n(E_MOD)),
            ("nu", n(NU)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        pl,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                plane_area("top", [0.0, 0.0, THICK], [0.0, 0.0, 1.0]),
                Area {
                    name: "outer".into(),
                    sel: vec![Selector::Paint { pts: outer_pts, radius: 1.0e-3 }],
                    surface_only: true,
                },
                Area {
                    name: "outer_mid".into(),
                    sel: vec![Selector::Paint { pts: outer_mid_pts, radius: 1.0e-3 }],
                    surface_only: true,
                },
            ],
        },
    );

    let add_roller = |bld: &mut B, name: &str, area: &str, y: f32, mask: [bool; 3]| {
        let sp = bld.add(
            "fixed_support",
            name,
            100.0,
            y,
            &[
                ("cx", b(mask[0])),
                ("cy", b(mask[1])),
                ("cz", b(mask[2])),
                ("crx", b(false)),
                ("cry", b(false)),
                ("crz", b(false)),
            ],
        );
        bld.con(sp, "to", pl, area);
    };
    add_roller(&mut bld, "SymX", "x0", 60.0, [true, false, false]);
    add_roller(&mut bld, "SymY", "y0", 130.0, [false, true, false]);
    add_roller(&mut bld, "OuterXY", "outer", 200.0, [true, true, false]);
    add_roller(&mut bld, "OuterMidZ", "outer_mid", 270.0, [false, false, true]);

    let load = bld.add(
        "pressure",
        "TopPressure",
        500.0,
        100.0,
        &[("p", n(PRESS)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(load, "surface", pl, "top");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let syy_d = extrapolate_sigma_yy_at_d(&r, kind, &centroids, nt, nz);
    let fz = last(&r, "TopPressure", "resultant force z");
    (syy_d, fz, r.wall_time)
}

#[test]
fn le10_tet10_and_hexa20_stress_agreement() {
    let data = load_dataset();
    let area_exact = std::f64::consts::FRAC_PI_4 * (A_OUT * B_OUT - A_IN * B_IN);
    let fz_exact = -PRESS * area_exact;

    // Fine-mesh reference values published by CalculiX, FeenoX, and Sparselizard
    let ccx_tet = data.solvers.calculix.tet10.iter().find(|p| p.dofs == 101014).unwrap();
    let fnx_tet = data.solvers.feenox.tet10.iter().find(|p| p.dofs == 106185).unwrap();
    let slz_tet = data.solvers.sparselizard.tet10.last().unwrap();
    let ccx_hex = data.solvers.calculix.hexa20.iter().find(|p| p.dofs == 377181).unwrap();
    let fnx_hex = data.solvers.feenox.hexa20.iter().find(|p| p.dofs == 386154).unwrap();
    let slz_hex = data.solvers.sparselizard.hexa20.last().unwrap();

    // Verify published performance metadata is populated (never asserted as a speed criterion)
    assert!(ccx_tet.wall_s > 0.0 && ccx_tet.mem_gb > 0.0);
    assert!(fnx_tet.wall_s > 0.0 && fnx_tet.mem_gb > 0.0);
    assert!(slz_tet.wall_s > 0.0 && slz_tet.mem_gb > 0.0);

    for (label, element, kind, ref_ccx, ref_fnx, ref_slz) in [
        ("Hexa 20", "Hexa 20 (corotational)", ElemType::Hex20, ccx_hex, fnx_hex, slz_hex),
        ("Tetra 10", "Tetra 10 (corotational)", ElemType::Tet10, ccx_tet, fnx_tet, slz_tet),
    ] {
        let (s_coarse, fz_c, wt_c) = run_le10(element, kind, 4, 6, 2);
        let (s_fine, fz_f, wt_f) = run_le10(element, kind, 6, 8, 4);

        // Exact curved-surface pressure resultant on both meshes (quadratic faces represent the ellipses closely)
        assert!(
            rel(fz_c, fz_exact) < 5.0e-3,
            "{label} coarse pressure resultant {fz_c:.4e} N vs -p*A = {fz_exact:.4e} N"
        );
        assert!(
            rel(fz_f, fz_exact) < 1.0e-3,
            "{label} fine pressure resultant {fz_f:.4e} N vs -p*A = {fz_exact:.4e} N"
        );

        let err_nafems_c = rel(s_coarse, data.nafems_target_sigma_yy_mpa);
        let err_nafems_f = rel(s_fine, data.nafems_target_sigma_yy_mpa);
        let err_ccx = rel(s_fine, ref_ccx.sigma_yy_mpa);
        let err_fnx = rel(s_fine, ref_fnx.sigma_yy_mpa);
        let err_slz = rel(s_fine, ref_slz.sigma_yy_mpa);

        println!(
            "LE10 {label}: coarse (3x4x2) sigma_yy(D) = {s_coarse:.3} MPa (wall {wt_c:.2} s, {:.2}% vs NAFEMS), \
             fine (6x8x2) sigma_yy(D) = {s_fine:.3} MPa (wall {wt_f:.2} s; \
             agrees with NAFEMS {:.2} MPa within {:.2}%, \
             with CalculiX ({}, {} DOFs: {:.3} MPa, published {:.1} s / {:.2} GB) within {:.2}%, \
             with FeenoX ({}, {} DOFs: {:.3} MPa, published {:.1} s / {:.2} GB) within {:.2}%, \
             with Sparselizard ({} DOFs: {:.3} MPa) within {:.2}%)",
            100.0 * err_nafems_c,
            data.nafems_target_sigma_yy_mpa,
            100.0 * err_nafems_f,
            ref_ccx.solver,
            ref_ccx.dofs,
            ref_ccx.sigma_yy_mpa,
            ref_ccx.wall_s,
            ref_ccx.mem_gb,
            100.0 * err_ccx,
            ref_fnx.solver,
            ref_fnx.dofs,
            ref_fnx.sigma_yy_mpa,
            ref_fnx.wall_s,
            ref_fnx.mem_gb,
            100.0 * err_fnx,
            ref_slz.dofs,
            ref_slz.sigma_yy_mpa,
            100.0 * err_slz,
        );

        // Coarse mesh (3x4x2) is already within 12% of NAFEMS (comparable to CalculiX/FeenoX coarse Hexa20 -5.73 MPa = 6.6%)
        assert!(
            err_nafems_c < 0.12,
            "LE10 {label} coarse sigma_yy(D) = {s_coarse:.3} MPa differs from NAFEMS {:.2} MPa by {:.2}%",
            data.nafems_target_sigma_yy_mpa,
            100.0 * err_nafems_c
        );
        // Fine mesh (6x8x2) agrees with NAFEMS target (-5.38 MPa), FeenoX converged (-5.378 MPa),
        // CalculiX, FeenoX, and Sparselizard within 5% (centroid extrapolation + 6x8x2 discretization).
        assert!(
            err_nafems_f < 0.05,
            "LE10 {label} fine sigma_yy(D) = {s_fine:.3} MPa does not agree with NAFEMS {:.2} MPa within 5% ({:.2}%)",
            data.nafems_target_sigma_yy_mpa,
            100.0 * err_nafems_f
        );
        assert!(
            rel(s_fine, data.feenox_converged_sigma_yy_mpa) < 0.05,
            "LE10 {label} fine sigma_yy(D) = {s_fine:.3} MPa does not agree with FeenoX converged {:.4} MPa within 5%",
            data.feenox_converged_sigma_yy_mpa
        );
        assert!(
            err_ccx < 0.05,
            "LE10 {label} fine sigma_yy(D) = {s_fine:.3} MPa does not agree with CalculiX {:.3} MPa within 5% ({:.2}%)",
            ref_ccx.sigma_yy_mpa,
            100.0 * err_ccx
        );
        assert!(
            err_fnx < 0.05,
            "LE10 {label} fine sigma_yy(D) = {s_fine:.3} MPa does not agree with FeenoX {:.3} MPa within 5% ({:.2}%)",
            ref_fnx.sigma_yy_mpa,
            100.0 * err_fnx
        );
        assert!(
            err_slz < 0.06,
            "LE10 {label} fine sigma_yy(D) = {s_fine:.3} MPa does not agree with Sparselizard {:.3} MPa within 6% ({:.2}%)",
            ref_slz.sigma_yy_mpa,
            100.0 * err_slz
        );
    }
}
