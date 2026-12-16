//! Mesh refinement of the solid elements on the thick-walled cylinder under internal pressure with open ends
//! (Lamé): the radial displacement of the bore is u(ri) = (p·ri/E)·((ro² + ri²)/(ro² − ri²) + ν). Source: Timoshenko
//! and Goodier, Theory of Elasticity, section 28 (plane strain, free ends: the radial displacement does not depend on
//! the axial strain).
//!
//! A quarter ring ri = 50 mm, ro = 100 mm, 20 mm long, E = 200 GPa, ν = 0.3, p = 100 MPa on the bore, symmetry rollers on
//! x = 0, y = 0 and z = 0. The mesh is written here as a structured polar grid (nr × nθ × 1 cells, every node on the
//! true circles) so that the three refinements nr = 2, 4, 8 (nθ = 3, 6, 12) are exact halvings of one another, which a
//! free mesher does not give: for Tetra 10 (each cell cut into six tetrahedra), Hexa 8 and Hexa 20. u(ri) = 4.9167e-5 m.
//!
//! Expected order: Hexa 8 (trilinear, bore carried by flat quadrilaterals) converges at second order (p = 2).
//! Quadratic Hexa 20 and Tetra 10 use curved quadratic surface Gauss integration for the bore pressure load and
//! third-order isoparametric interpolation, converging at third order (p >= 2.7; theoretical p = 3).
//!
//! Richardson extrapolation of the two finest meshes (`u + (u8 - u4) / (2^p - 1)` with `p = 2` for Hexa 8 and
//! `p = 3` for quadratic elements) reproduces the Lamé closed form within 0.1 %, ruling out a converged but
//! wrong value. The pressure resultant p·ri·L is checked on every mesh.

use crate::common::*;
use std::f64::consts::FRAC_PI_2;

const RI: f64 = 0.05;
const RO: f64 = 0.1;
const L: f64 = 0.02;
const E: f64 = 2e11;
const NU: f64 = 0.3;
const PR: f64 = 1e8;

#[derive(Clone, Copy)]
enum Kind {
    Hex8,
    Hex20,
    Tet10,
}

/// Gmsh v2 file of the quarter ring: `nr` cells through the wall, `nt` over the quarter circle, one cell along z.
/// The nodes lie on the lattice of half cells (r, θ, z), so the mid-edge nodes of the quadratic elements are the
/// parametric midpoints of their edges (on the circles for edges along θ).
fn write_mesh(path: &str, kind: Kind, nr: usize, nt: usize) {
    let (na, nb, nc) = (2 * nr, 2 * nt, 2usize);
    let id = |p: [usize; 3]| (p[0] * (nb + 1) + p[1]) * (nc + 1) + p[2] + 1;
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", (na + 1) * (nb + 1) * (nc + 1));
    for a in 0..=na {
        for bb in 0..=nb {
            for c in 0..=nc {
                let r = RI + (RO - RI) * a as f64 / na as f64;
                let th = FRAC_PI_2 * bb as f64 / nb as f64;
                let z = L * c as f64 / nc as f64;
                s += &format!("{} {:.17e} {:.17e} {:.17e}\n", id([a, bb, c]), r * th.cos(), r * th.sin(), z);
            }
        }
    }
    s += "$EndNodes\n";
    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let mut elems: Vec<(u32, Vec<usize>)> = vec![];
    for i in 0..nr {
        for j in 0..nt {
            let cell: Vec<[usize; 3]> = corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * d[2]]).collect();
            match kind {
                Kind::Hex8 => elems.push((5, cell.iter().map(|p| id(*p)).collect())),
                Kind::Hex20 => {
                    // Gmsh edge order of the 20-node hexahedron: 01 03 04 12 15 23 26 37 45 47 56 67
                    let edges = [
                        (0, 1),
                        (0, 3),
                        (0, 4),
                        (1, 2),
                        (1, 5),
                        (2, 3),
                        (2, 6),
                        (3, 7),
                        (4, 5),
                        (4, 7),
                        (5, 6),
                        (6, 7),
                    ];
                    let mut v: Vec<usize> = cell.iter().map(|p| id(*p)).collect();
                    v.extend(edges.iter().map(|(p, q)| id(mid(cell[*p], cell[*q]))));
                    elems.push((17, v));
                }
                Kind::Tet10 => {
                    // six tetrahedra around the diagonal 0-6 of the cell, all with positive volume;
                    // Gmsh edge order of the 10-node tetrahedron: 01 12 20 03 23 13
                    for t in [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]] {
                        let q: Vec<[usize; 3]> = t.iter().map(|k| cell[*k]).collect();
                        let mut v: Vec<usize> = q.iter().map(|p| id(*p)).collect();
                        v.extend(
                            [(0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3)].iter().map(|(p, r)| id(mid(q[*p], q[*r]))),
                        );
                        elems.push((11, v));
                    }
                }
            }
        }
    }
    s += &format!("$Elements\n{}\n", elems.len());
    for (k, (t, v)) in elems.iter().enumerate() {
        s += &format!("{} {t} 2 0 1 {}\n", k + 1, v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write the mesh");
}

/// Radial displacement of the bore node on the symmetry plane y = 0 (so u_r = u_x) and the pressure resultant.
fn bore_displacement(element: &str, kind: Kind, nr: usize, nt: usize) -> (f64, f64) {
    let tag = match kind {
        Kind::Hex8 => "hex8",
        Kind::Hex20 => "hex20",
        Kind::Tet10 => "tet10",
    };
    let path = std::env::temp_dir()
        .join(format!("omp_lame_{}_{tag}_{nr}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_mesh(&path, kind, nr, nt);
    let plane = |name: &str, normal: [f64; 3]| fe::Area {
        name: name.into(),
        sel: vec![fe::Selector::Plane { point: [0.0; 3], normal, tol: 1e-6 }],
        surface_only: true,
    };
    // the bore faces: the nodes within a sphere around the mid-length point that reaches the bore corners (distance
    // sqrt(ri² + (L/2)²)) but not the first node layer inside the wall
    let bore = fe::Area {
        name: "bore".into(),
        sel: vec![fe::Selector::Sphere { center: [0.0, 0.0, 0.5 * L], r: RI.hypot(0.5 * L) + 1e-4 }],
        surface_only: true,
    };
    let mut bld = B::new("cylinder", "");
    let cy = bld.add(
        "fe_solid",
        "Cylinder",
        300.0,
        100.0,
        &[("element", ch(element)), ("E", n(E)), ("nu", n(NU)), ("rho", n(7800.0)), ("gravity", b(false))],
    );
    bld.set_fe(
        cy,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: fe::Plane::default(),
            areas: vec![
                bore,
                near_area("probe", [RI, 0.0, 0.5 * L]),
                plane("x0", [1.0, 0.0, 0.0]),
                plane("y0", [0.0, 1.0, 0.0]),
                plane("z0", [0.0, 0.0, 1.0]),
            ],
        },
    );
    // symmetry rollers: each holds the normal displacement of one flat face
    for (k, (area, mask)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz")].iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == mask))).collect();
        let sp = bld.add("fixed_support", &format!("Roller {area}"), 100.0, 100.0 + 80.0 * k as f32, &prm);
        bld.con(sp, "to", cy, area);
    }
    let p = bld.add("pressure", "Inner pressure", 500.0, 100.0, &[("p", n(PR)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(p, "surface", cy, "bore");
    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);
    (last(&r, "Cylinder", "probe displacement x"), last(&r, "Inner pressure", "resultant force x"))
}

#[test]
fn solid_element_convergence_lame() {
    let exact = PR * RI / E * ((RO * RO + RI * RI) / (RO * RO - RI * RI) + NU);
    let fx_exact = PR * RI * L;
    for (element, kind) in [
        ("Hexa 8 (corotational)", Kind::Hex8),
        ("Hexa 20 (corotational)", Kind::Hex20),
        ("Tetra 10 (corotational)", Kind::Tet10),
    ] {
        let mut ur = vec![];
        for (nr, nt) in [(2, 3), (4, 6), (8, 12)] {
            let (u_r, fx) = bore_displacement(element, kind, nr, nt);
            assert!(
                rel(fx, fx_exact) < 1e-4,
                "{element} nr = {nr}: pressure resultant {fx:.5e} N vs p·ri·L = {fx_exact:.5e} N"
            );
            ur.push(u_r);
        }
        let (min_order, rich_div) = match kind {
            Kind::Hex8 => (1.8, 3.0),
            Kind::Hex20 | Kind::Tet10 => (2.7, 7.0),
        };
        let err: Vec<f64> = ur.iter().map(|v| v / exact - 1.0).collect();
        let p01 = (err[0] / err[1]).abs().log2();
        let p12 = (err[1] / err[2]).abs().log2();
        let limit = ur[2] + (ur[2] - ur[1]) / rich_div;
        println!(
            "{element}: u(ri)/Lamé − 1 = {:+.5} / {:+.5} / {:+.5} at nr = 2 / 4 / 8, observed order {p01:.2} and {p12:.2}, extrapolated {:+.5}",
            err[0],
            err[1],
            err[2],
            limit / exact - 1.0
        );
        assert!(
            err[1].abs() < err[0].abs() && err[2].abs() < err[1].abs(),
            "{element}: error not decreasing ({err:?})"
        );
        let p01_sign_cross = err[0] * err[1] < 0.0 && err[0].abs() < 1e-4;
        assert!(
            (p01 >= min_order || p01_sign_cross) && p12 >= min_order,
            "{element}: observed order {p01:.2} / {p12:.2} below {min_order} (errors {err:?})"
        );
        assert!(err[2].abs() < 0.005, "{element}: error {:+.5} at the finest mesh", err[2]);
        assert!(rel(limit, exact) < 1e-3, "{element}: extrapolated u(ri) = {limit:.5e} vs Lamé {exact:.5e} m");
    }
}
