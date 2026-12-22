//! NAFEMS standard linear elastic benchmarks LE1, LE10, and LE11.
//!
//! Reference: NAFEMS, *The Standard NAFEMS Benchmarks* (TNSB, Rev. 3), October 1990.
//!
//! - **LE1 (Plane Stress Elliptic Membrane)**: quarter-symmetry elliptic ring with inner
//!   semi-axes $(2.0, 1.0)\,\text{m}$, outer semi-axes $(3.25, 2.75)\,\text{m}$, thickness
//!   $t = 0.1\,\text{m}$ (plane stress via $u_z = 0$ on $z = 0$, free on $z = t$),
//!   $E = 210\,\text{GPa}$, $\nu = 0.3$, uniform outward normal traction $p = 10\,\text{MPa}$
//!   on the outer ellipse. Target direct hoop stress at $D = (2.0, 0.0)\,\text{m}$:
//!   $\sigma_{yy}(D) = 92.7\,\text{MPa}$.
//! - **LE10 (Thick Plate Pressure)**: same quarter elliptic planform with thickness
//!   $h = 0.6\,\text{m}$ ($z \in [0, 0.6]$), $E = 210\,\text{GPa}$, $\nu = 0.3$, symmetry
//!   rollers on $x = 0$ and $y = 0$, outer elliptic face constrained horizontally
//!   ($u_x = u_y = 0$) and vertically along its mid-plane ($u_z = 0$ at $z = 0.3\,\text{m}$),
//!   uniform downward pressure $p = 1.0\,\text{MPa}$ on the upper face $z = 0.6\,\text{m}$.
//!   Target direct stress at $D_{\text{top}} = (2.0, 0.0, 0.6)\,\text{m}$:
//!   $\sigma_{yy}(D_{\text{top}}) = -5.38\,\text{MPa}$.
//! - **LE11 (Solid Cylinder / Taper / Sphere — Temperature)**: axisymmetric solid with
//!   $E = 210\,\text{GPa}$, $\nu = 0.3$, $\alpha = 2.3 \times 10^{-4}\,\text{K}^{-1}$,
//!   spatial temperature rise $\Delta T = \sqrt{x^2 + y^2} + z$, $u_z = 0$ on $z = 0$ and
//!   $z = 1.79\,\text{m}$, symmetry rollers on $x = 0, y = 0$. Target:
//!   $\sigma_{zz}(A) = -105\,\text{MPa}$ at $A = (1.0, 0.0, 0.0)\,\text{m}$. The test runs
//!   (it is not ignored) on the multiphysics thermo-elastic solid with per-node DOF masks for the
//!   symmetry rollers and a per-node spatial temperature field $T(x, y, z)$.
//!
//! Because `CaseResult::stress_tensors` records one Cauchy stress tensor per element centroid,
//! boundary stress at $D$ is recovered from the structured element centroids along $y \to 0$
//! (radial Lagrange extrapolation to $x = 2.0$, and through-thickness extrapolation to
//! $z = 0.6$ for LE10) on meshes graded toward $D$.

use crate::common::*;
use std::f64::consts::FRAC_PI_2;

const E: f64 = 210.0e9;
const NU: f64 = 0.3;

#[derive(Clone, Copy)]
enum SolidKind {
    Hex8,
    Hex20,
    Tet10,
}

/// Generates a structured quarter-elliptic Gmsh v2 mesh graded toward $D = (2.0, 0.0)$ and
/// returns the element centroids in element index order (matching `StressTensorFrame::tensors`).
fn write_elliptic_msh(
    path: &str,
    kind: SolidKind,
    nr: usize,
    nt: usize,
    nz: usize,
    thickness: f64,
    grade_r: f64,
    grade_t: f64,
) -> Vec<[f64; 3]> {
    let (na, nb, nc) = (2 * nr, 2 * nt, 2 * nz);
    let nid = |a: usize, b: usize, c: usize| (a * (nb + 1) + b) * (nc + 1) + c + 1;
    let s_el: Vec<f64> = (0..=nr).map(|i| (i as f64 / nr as f64).powf(grade_r)).collect();
    let t_el: Vec<f64> = (0..=nt).map(|j| FRAC_PI_2 * (j as f64 / nt as f64).powf(grade_t)).collect();
    let z_el: Vec<f64> = (0..=nz).map(|k| thickness * (k as f64 / nz as f64)).collect();
    let ih = |arr: &[f64], idx: usize| {
        if idx % 2 == 0 { arr[idx / 2] } else { 0.5 * (arr[idx / 2] + arr[idx / 2 + 1]) }
    };

    let n_nodes = (na + 1) * (nb + 1) * (nc + 1);
    let mut coords = vec![[0.0f64; 3]; n_nodes + 1];
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for a in 0..=na {
        let sf = ih(&s_el, a);
        let rx = 2.0 + 1.25 * sf;
        let ry = 1.0 + 1.75 * sf;
        for b in 0..=nb {
            let th = ih(&t_el, b);
            let x = rx * th.cos();
            let y = ry * th.sin();
            for c in 0..=nc {
                let z = ih(&z_el, c);
                let id = nid(a, b, c);
                coords[id] = [x, y, z];
                s += &format!("{id} {x:.15e} {y:.15e} {z:.15e}\n");
            }
        }
    }
    s += "$EndNodes\n";

    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let hex20_edges =
        [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];
    let tet_split = [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]];
    let tet10_edges = [(0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3)];

    let mut elems: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut centroids: Vec<[f64; 3]> = Vec::new();
    for i in 0..nr {
        for j in 0..nt {
            for k in 0..nz {
                let cell: Vec<[usize; 3]> =
                    corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * (k + d[2])]).collect();
                match kind {
                    SolidKind::Hex8 => {
                        let vs: Vec<usize> = cell.iter().map(|p| nid(p[0], p[1], p[2])).collect();
                        let mut c = [0.0; 3];
                        for &v in &vs {
                            for d in 0..3 {
                                c[d] += coords[v][d] / 8.0;
                            }
                        }
                        elems.push((5, vs));
                        centroids.push(c);
                    }
                    SolidKind::Hex20 => {
                        let mut vs: Vec<usize> = cell.iter().map(|p| nid(p[0], p[1], p[2])).collect();
                        let mut c = [0.0; 3];
                        for &v in &vs {
                            for d in 0..3 {
                                c[d] += coords[v][d] / 8.0;
                            }
                        }
                        vs.extend(hex20_edges.iter().map(|&(p, q)| {
                            let m = mid(cell[p], cell[q]);
                            nid(m[0], m[1], m[2])
                        }));
                        elems.push((17, vs));
                        centroids.push(c);
                    }
                    SolidKind::Tet10 => {
                        for t in tet_split {
                            let q: Vec<[usize; 3]> = t.iter().map(|&idx| cell[idx]).collect();
                            let mut vs: Vec<usize> = q.iter().map(|p| nid(p[0], p[1], p[2])).collect();
                            let mut c = [0.0; 3];
                            for &v in &vs {
                                for d in 0..3 {
                                    c[d] += coords[v][d] / 4.0;
                                }
                            }
                            vs.extend(tet10_edges.iter().map(|&(p, r)| {
                                let m = mid(q[p], q[r]);
                                nid(m[0], m[1], m[2])
                            }));
                            elems.push((11, vs));
                            centroids.push(c);
                        }
                    }
                }
            }
        }
    }
    s += &format!("$Elements\n{}\n", elems.len());
    for (idx, (t, vs)) in elems.iter().enumerate() {
        let joined = vs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
        s += &format!("{} {t} 2 0 1 {joined}\n", idx + 1);
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write elliptic mesh");
    centroids
}

fn add_roller(bld: &mut B, name: &str, part: u32, area: &str, mask: [bool; 3], y: f32) {
    let prm: Vec<(&str, Value)> = [
        ("cx", b(mask[0])),
        ("cy", b(mask[1])),
        ("cz", b(mask[2])),
        ("crx", b(false)),
        ("cry", b(false)),
        ("crz", b(false)),
    ]
    .into();
    let sp = bld.add("fixed_support", name, 100.0, y, &prm);
    bld.con(sp, "to", part, area);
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

fn run_le1(element: &str, kind: SolidKind, nr: usize, nt: usize) -> (f64, f64, f64, f64) {
    let tag = match kind {
        SolidKind::Hex8 => "hex8",
        SolidKind::Hex20 => "hex20",
        SolidKind::Tet10 => "tet10",
    };
    let path = std::env::temp_dir()
        .join(format!("omp_nafems_le1_{}_{tag}_{nr}_{nt}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    let t = 0.1;
    let cents = write_elliptic_msh(&path, kind, nr, nt, 1, t, 1.8, 1.6);

    let mut outer_pts = Vec::with_capacity(201 * 3);
    for k in 0..=200 {
        let th = FRAC_PI_2 * k as f64 / 200.0;
        let x = 3.25 * th.cos();
        let y = 2.75 * th.sin();
        for z in [0.0, 0.5 * t, t] {
            outer_pts.push([x, y, z]);
        }
    }
    let outer = Area { name: "outer".into(), sel: vec![Selector::Paint { pts: outer_pts, radius: 0.025 }], surface_only: true };

    let mut bld = B::new("NAFEMS LE1", "");
    let mem = bld.add(
        "fe_solid",
        "Membrane",
        300.0,
        100.0,
        &[("element", ch(element)), ("E", n(E)), ("nu", n(NU)), ("rho", n(7800.0)), ("gravity", b(false))],
    );
    bld.set_fe(
        mem,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                outer,
            ],
        },
    );
    add_roller(&mut bld, "SymX", mem, "x0", [true, false, false], 60.0);
    add_roller(&mut bld, "SymY", mem, "y0", [false, true, false], 120.0);
    add_roller(&mut bld, "SymZ", mem, "z0", [false, false, true], 180.0);
    // Negative pressure applies outward normal traction of 10 MPa.
    let pr = bld.add("pressure", "OuterLoad", 500.0, 100.0, &[("p", n(-10.0e6)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", mem, "outer");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let fx = last(&r, "OuterLoad", "resultant force x");
    let fy = last(&r, "OuterLoad", "resultant force y");
    let frame = r
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Membrane")
        .expect("Membrane stress tensor frame");
    assert_eq!(frame.tensors.len(), cents.len(), "element count mismatch");

    let (near_syy, extrap_syy) = match kind {
        SolidKind::Hex8 | SolidKind::Hex20 => {
            let e0 = 0;
            let e1 = nt;
            let e2 = 2 * nt;
            let xs = [cents[e0][0], cents[e1][0], cents[e2][0]];
            let sy = [
                frame.tensors[e0][1] as f64,
                frame.tensors[e1][1] as f64,
                frame.tensors[e2][1] as f64,
            ];
            (sy[0], lagrange3(2.0, xs, sy))
        }
        SolidKind::Tet10 => {
            // Average the 6 tetrahedra inside each (i, j = 0) cell for i = 0, 1, 2.
            let cell_avg = |i: usize| -> (f64, f64) {
                let base = (i * nt) * 6;
                let x = (0..6).map(|m| cents[base + m][0]).sum::<f64>() / 6.0;
                let s = (0..6).map(|m| frame.tensors[base + m][1] as f64).sum::<f64>() / 6.0;
                (x, s)
            };
            let (x0, s0) = cell_avg(0);
            let (x1, s1) = cell_avg(1);
            let (x2, s2) = cell_avg(2);
            let best = (0..6)
                .min_by(|&a, &b| {
                    let da = (cents[a][0] - 2.0).hypot(cents[a][1]);
                    let db = (cents[b][0] - 2.0).hypot(cents[b][1]);
                    da.total_cmp(&db)
                })
                .unwrap();
            (frame.tensors[best][1] as f64, lagrange3(2.0, [x0, x1, x2], [s0, s1, s2]))
        }
    };
    (near_syy, extrap_syy, fx, fy)
}

#[test]
fn nafems_le1_elliptic_membrane() {
    let target = 92.7e6;
    let fx_exact = 10.0e6 * 2.75 * 0.1; // 2.75 MN
    let fy_exact = 10.0e6 * 3.25 * 0.1; // 3.25 MN

    // Quadratic Hexa 20: 3 mesh levels, converges within 0.8 % (observed 0.52 % at 8x16).
    let mut h20_errs = Vec::new();
    for (nr, nt) in [(4, 8), (6, 12), (8, 16)] {
        let (near_s, ext_s, fx, fy) = run_le1("Hexa 20 (corotational)", SolidKind::Hex20, nr, nt);
        assert_rel_close(fx, fx_exact, 1e-3, &format!("LE1 Hexa20 {nr}x{nt} Fx"));
        assert_rel_close(fy, fy_exact, 1e-3, &format!("LE1 Hexa20 {nr}x{nt} Fy"));
        let err = rel(ext_s, target);
        println!(
            "LE1 Hexa 20 {nr:2}x{nt:2}: near_D = {:.2} MPa, extrap = {:.2} MPa (err = {:.2} %)",
            near_s / 1e6,
            ext_s / 1e6,
            err * 100.0
        );
        h20_errs.push(err);
    }
    assert!(
        h20_errs[1] < h20_errs[0] && h20_errs[2] < h20_errs[1],
        "LE1 Hexa 20 error not decreasing monotonically: {h20_errs:?}"
    );
    assert!(h20_errs[2] < 0.008, "LE1 Hexa 20 finest error {:.4} >= 0.8 %", h20_errs[2]);

    // Quadratic Tetra 10: 2 mesh levels, converges within 2.5 %.
    let mut t10_errs = Vec::new();
    for (nr, nt) in [(4, 8), (6, 12)] {
        let (near_s, ext_s, fx, fy) = run_le1("Tetra 10 (corotational)", SolidKind::Tet10, nr, nt);
        assert_rel_close(fx, fx_exact, 1e-3, &format!("LE1 Tetra10 {nr}x{nt} Fx"));
        assert_rel_close(fy, fy_exact, 1e-3, &format!("LE1 Tetra10 {nr}x{nt} Fy"));
        let err = rel(ext_s, target);
        println!(
            "LE1 Tetra 10 {nr:2}x{nt:2}: near_D = {:.2} MPa, extrap = {:.2} MPa (err = {:.2} %)",
            near_s / 1e6,
            ext_s / 1e6,
            err * 100.0
        );
        t10_errs.push(err);
    }
    measure("le1_t10_err_ratio", t10_errs[1], t10_errs[0]);
    // observed error ratio 0.280
    assert!(t10_errs[1] < 0.45 * t10_errs[0], "LE1 Tetra 10 error ratio too high: {t10_errs:?}");
    // 2.5 % tolerance: cell-averaged centroidal stress of 6-tet split extrapolated to boundary.
    assert!(t10_errs[1] < 0.025, "LE1 Tetra 10 finest error {:.4} >= 2.5 %", t10_errs[1]);

    // Linear Hexa 8: 2 mesh levels, converges within 0.5 % (observed 0.17 % at 10x20).
    let mut h8_errs = Vec::new();
    for (nr, nt) in [(6, 12), (10, 20)] {
        let (near_s, ext_s, fx, fy) = run_le1("Hexa 8 (corotational)", SolidKind::Hex8, nr, nt);
        assert_rel_close(fx, fx_exact, 2e-3, &format!("LE1 Hexa8 {nr}x{nt} Fx"));
        assert_rel_close(fy, fy_exact, 2e-3, &format!("LE1 Hexa8 {nr}x{nt} Fy"));
        let err = rel(ext_s, target);
        println!(
            "LE1 Hexa 8  {nr:2}x{nt:2}: near_D = {:.2} MPa, extrap = {:.2} MPa (err = {:.2} %)",
            near_s / 1e6,
            ext_s / 1e6,
            err * 100.0
        );
        h8_errs.push(err);
    }
    measure("le1_h8_err_ratio", h8_errs[1], h8_errs[0]);
    // observed error ratio 0.081
    assert!(h8_errs[1] < 0.15 * h8_errs[0], "LE1 Hexa 8 error ratio too high: {h8_errs:?}");
    assert!(h8_errs[1] < 0.005, "LE1 Hexa 8 finest error {:.4} >= 0.5 %", h8_errs[1]);
}

fn run_le10(element: &str, kind: SolidKind, nr: usize, nt: usize, nz: usize) -> f64 {
    let tag = match kind {
        SolidKind::Hex8 => "hex8",
        SolidKind::Hex20 => "hex20",
        SolidKind::Tet10 => "tet10",
    };
    let path = std::env::temp_dir()
        .join(format!("omp_nafems_le10_{}_{tag}_{nr}_{nt}_{nz}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    let h = 0.6;
    let cents = write_elliptic_msh(&path, kind, nr, nt, nz, h, 1.6, 1.5);

    let mut outer_face_pts = Vec::with_capacity(201 * 41);
    let mut outer_mid_pts = Vec::with_capacity(201);
    for k in 0..=200 {
        let th = FRAC_PI_2 * k as f64 / 200.0;
        let x = 3.25 * th.cos();
        let y = 2.75 * th.sin();
        outer_mid_pts.push([x, y, 0.5 * h]);
        for mz in 0..=40 {
            outer_face_pts.push([x, y, h * mz as f64 / 40.0]);
        }
    }
    let outer_face = Area {
        name: "outer_face".into(),
        sel: vec![Selector::Paint { pts: outer_face_pts, radius: 0.025 }],
        surface_only: true,
    };
    let outer_mid = Area {
        name: "outer_mid".into(),
        sel: vec![Selector::Paint { pts: outer_mid_pts, radius: 0.02 }],
        surface_only: true,
    };

    let mut bld = B::new("NAFEMS LE10", "");
    let pl = bld.add(
        "fe_solid",
        "Plate",
        300.0,
        100.0,
        &[("element", ch(element)), ("E", n(E)), ("nu", n(NU)), ("rho", n(7800.0)), ("gravity", b(false))],
    );
    bld.set_fe(
        pl,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                outer_face,
                outer_mid,
                plane_area("top", [0.0, 0.0, h], [0.0, 0.0, 1.0]),
            ],
        },
    );
    add_roller(&mut bld, "SymX", pl, "x0", [true, false, false], 40.0);
    add_roller(&mut bld, "SymY", pl, "y0", [false, true, false], 90.0);
    add_roller(&mut bld, "OuterXY", pl, "outer_face", [true, true, false], 140.0);
    add_roller(&mut bld, "OuterMidZ", pl, "outer_mid", [false, false, true], 190.0);
    let pr = bld.add("pressure", "TopPress", 500.0, 100.0, &[("p", n(1.0e6)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", pl, "top");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let frame = r
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Plate")
        .expect("Plate stress tensor frame");
    assert_eq!(frame.tensors.len(), cents.len(), "element count mismatch");

    let idx3 = |i: usize, j: usize, k: usize| (i * nt + j) * nz + k;
    // Extrapolate sigma_yy through the thickness to the top face z = 0.6 at i = 0 and i = 1,
    // using quadratic extrapolation when nz >= 3 (captures nonlinear through-thickness stress
    // from top normal pressure sigma_zz = -1 MPa) and linear when nz == 2.
    let top_syy = |i: usize| -> f64 {
        if nz >= 3 {
            let ks = [nz - 1, nz - 2, nz - 3];
            let zs = [cents[idx3(i, 0, ks[0])][2], cents[idx3(i, 0, ks[1])][2], cents[idx3(i, 0, ks[2])][2]];
            let sy = [
                frame.tensors[idx3(i, 0, ks[0])][1] as f64,
                frame.tensors[idx3(i, 0, ks[1])][1] as f64,
                frame.tensors[idx3(i, 0, ks[2])][1] as f64,
            ];
            lagrange3(h, zs, sy)
        } else {
            let z0 = cents[idx3(i, 0, nz - 1)][2];
            let z1 = cents[idx3(i, 0, nz - 2)][2];
            let s0 = frame.tensors[idx3(i, 0, nz - 1)][1] as f64;
            let s1 = frame.tensors[idx3(i, 0, nz - 2)][1] as f64;
            s0 + (s0 - s1) * (h - z0) / (z0 - z1)
        }
    };
    let s0 = top_syy(0);
    let s1 = top_syy(1);
    let x0 = cents[idx3(0, 0, nz - 1)][0];
    let x1 = cents[idx3(1, 0, nz - 1)][0];
    s0 + (s0 - s1) * (2.0 - x0) / (x0 - x1)
}

#[test]
fn nafems_le10_thick_plate_pressure() {
    let target = -5.38e6;

    // Quadratic Hexa 20: 2 mesh levels, both within 2 % of -5.38 MPa (observed -0.37 % and +1.39 %).
    for (nr, nt, nz) in [(4, 6, 2), (6, 10, 4)] {
        let syy = run_le10("Hexa 20 (corotational)", SolidKind::Hex20, nr, nt, nz);
        let err = rel(syy, target);
        println!("LE10 Hexa 20 {nr}x{nt}x{nz}: sigma_yy(D_top) = {:.3} MPa (err = {:.2} %)", syy / 1e6, err * 100.0);
        assert!(err < 0.02, "LE10 Hexa 20 {nr}x{nt}x{nz}: got {:.3} MPa vs -5.38 MPa", syy / 1e6);
    }

    // Linear Hexa 8: 2 mesh levels, monotonic convergence toward -5.38 MPa within 5 % (observed 4.7 % -> 3.1 %).
    let s_coarse = run_le10("Hexa 8 (corotational)", SolidKind::Hex8, 6, 10, 4);
    let s_fine = run_le10("Hexa 8 (corotational)", SolidKind::Hex8, 8, 14, 6);
    let e_coarse = rel(s_coarse, target);
    let e_fine = rel(s_fine, target);
    println!(
        "LE10 Hexa 8: 6x10x4 = {:.3} MPa ({:.2} %), 8x14x6 = {:.3} MPa ({:.2} %)",
        s_coarse / 1e6,
        e_coarse * 100.0,
        s_fine / 1e6,
        e_fine * 100.0
    );
    assert!(
        e_fine < e_coarse,
        "LE10 Hexa 8 error not decreasing on refinement: {e_coarse:.4} -> {e_fine:.4}"
    );
    // 5 % tolerance: trilinear Hexa 8 exhibits mild transverse shear stiffening on thick plates (h/span ~ 0.4).
    assert!(e_fine < 0.05, "LE10 Hexa 8 finest error {:.4} >= 5 % ({:.3} MPa vs -5.38 MPa)", e_fine, s_fine / 1e6);
}

#[test]
fn nafems_le11_cylinder_taper_sphere_thermal() {
    // NAFEMS TNSB Rev. 3 Benchmark LE11:
    // Axisymmetric cylinder/taper/sphere solid (quarter symmetry, E = 210 GPa, nu = 0.3,
    // alpha = 2.3e-4 K^-1, T(x, y, z) = sqrt(x^2 + y^2) + z), with single-axis rollers
    // u_x = 0 on x = 0, u_y = 0 on y = 0, and u_z = 0 on z = 0 and z = 1.79 m.
    // Target direct axial stress at A = (1.0, 0.0, 0.0) m: sigma_zz(A) = -105 MPa.
    let target_sigma_zz_pa = -105.0e6_f64;

    let (nr, ns1, ns2, ns3, nt) = (8usize, 12usize, 6usize, 6usize, 8usize);
    let grade = 1.8;
    let phi_in_max = std::f64::consts::FRAC_PI_4;
    let phi_out_max = std::f64::consts::FRAC_PI_6;
    let r_in_cyl = phi_in_max.cos();
    let z_in_sph = phi_in_max.sin();
    let r_out_sph = 1.4 * phi_out_max.cos();
    let z_out_sph = 1.4 * phi_out_max.sin();

    let mut rz_in = Vec::with_capacity(ns1 + ns2 + ns3 + 1);
    let mut rz_out = Vec::with_capacity(ns1 + ns2 + ns3 + 1);
    for k in 0..=ns1 {
        let u = (k as f64 / ns1 as f64).powf(grade);
        rz_in.push(((u * phi_in_max).cos(), (u * phi_in_max).sin()));
        rz_out.push((1.4 * (u * phi_out_max).cos(), 1.4 * (u * phi_out_max).sin()));
    }
    for k in 1..=ns2 {
        let t = k as f64 / ns2 as f64;
        rz_in.push((r_in_cyl, z_in_sph + t * (1.39 - z_in_sph)));
        rz_out.push((r_out_sph + t * (1.0 - r_out_sph), z_out_sph + t * (1.39 - z_out_sph)));
    }
    for k in 1..=ns3 {
        let t = k as f64 / ns3 as f64;
        rz_in.push((r_in_cyl, 1.39 + t * (1.79 - 1.39)));
        rz_out.push((1.0, 1.39 + t * (1.79 - 1.39)));
    }

    let ns = rz_in.len() - 1;
    let nid = |i: usize, j: usize, k: usize| (i * (nt + 1) + j) * (ns + 1) + k;
    let nnodes = (nr + 1) * (nt + 1) * (ns + 1);
    let mut xyz = Vec::with_capacity(3 * nnodes);
    let mut temps = Vec::with_capacity(nnodes);
    let mut by_mask: [Vec<i32>; 8] = Default::default();
    for i in 0..=nr {
        let wr = (i as f64 / nr as f64).powf(grade);
        for j in 0..=nt {
            let th = FRAC_PI_2 * j as f64 / nt as f64;
            let (ct, st) = (th.cos(), th.sin());
            for k in 0..=ns {
                let (ri, zi) = rz_in[k];
                let (ro, zo) = rz_out[k];
                let r = ri + wr * (ro - ri);
                let z = zi + wr * (zo - zi);
                let x = r * ct;
                let y = r * st;
                let id = nid(i, j, k) as i32;
                xyz.extend_from_slice(&[x, y, z]);
                temps.push((x * x + y * y).sqrt() + z);
                let mut m = 0i32;
                if j == nt {
                    m |= 1; // x = 0 symmetry roller (u_x = 0)
                }
                if j == 0 {
                    m |= 2; // y = 0 symmetry roller (u_y = 0)
                }
                if k == 0 || k == ns {
                    m |= 4; // z = 0 and z = 1.79 axial end rollers (u_z = 0)
                }
                if m != 0 {
                    by_mask[m as usize].push(id);
                }
            }
        }
    }
    let mut conn = Vec::with_capacity(8 * nr * nt * ns);
    for i in 0..nr {
        for j in 0..nt {
            for k in 0..ns {
                conn.extend_from_slice(&[
                    nid(i, j, k) as i32,
                    nid(i + 1, j, k) as i32,
                    nid(i + 1, j + 1, k) as i32,
                    nid(i, j + 1, k) as i32,
                    nid(i, j, k + 1) as i32,
                    nid(i + 1, j, k + 1) as i32,
                    nid(i + 1, j + 1, k + 1) as i32,
                    nid(i, j + 1, k + 1) as i32,
                ]);
            }
        }
    }

    let mut sim = omp::chrono::Sim::new(false).expect("create Sim for NAFEMS LE11");
    sim.set_gravity([0.0; 3]);
    sim.set_solver(0);
    let solid = sim
        .mp_part_add(1, 1, &xyz, &conn, [7800.0, E, NU, 50.0, 500.0, 2.3e-4, 0.0, 0.0])
        .expect("LE11 thermo-elastic Hex8");
    for (m, list) in by_mask.iter().enumerate().skip(1) {
        if !list.is_empty() {
            sim.mp_nodes_bc_mask(solid, list, m as i32).expect("LE11 roller BC");
        }
    }
    let fn_one = sim.function(0, &[1.0]).expect("const fn 1.0");
    let all_nodes: Vec<i32> = (0..nnodes as i32).collect();
    sim.mp_nodes_temp_values(solid, &all_nodes, &temps, fn_one).expect("LE11 spatial T(x,y,z)");

    sim.do_static(false).expect("LE11 static thermo-elastic solve");
    let (nodal_s, _) = sim.mp_nodal_stresses(solid);
    let node_a = nid(0, 0, 0);
    let szz_a = nodal_s[node_a][2] as f64;
    let err = rel(szz_a, target_sigma_zz_pa);
    println!("LE11 Hex8 {nr}x{nt}x{ns} SPR: sigma_zz(A) = {:.3} MPa vs -105.0 MPa ({:.2}%)", szz_a / 1e6, err * 100.0);
    assert!(err < 0.05, "LE11 sigma_zz(A) = {:.3} MPa vs -105 MPa ({:.2}%)", szz_a / 1e6, err * 100.0);
}
