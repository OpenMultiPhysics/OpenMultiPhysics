//! Cook's tapered membrane panel benchmark across 2D solids (Q4, Q8), 3D solids (Hexa 8, Hexa 20),
//! and shells (Reissner 4-node).
//!
//! Problem definition (Cook 1974; Cook, Malkus, Plesha & Witt, *Concepts and Applications of Finite
//! Element Analysis*; Fredriksson & Ottosen 2004):
//! - Tapered trapezoidal panel with corners $(0, 0)$, $(48, 44)$, $(48, 60)$, $(0, 44)$.
//! - Left edge ($x = 0$, length $44$) clamped ($u_x = u_y = 0$).
//! - Right edge ($x = 48$, length $16$) carries a uniform vertical shear traction $q_y = 1/16$
//!   (total shear load $F_y = 1$).
//! - Plane stress with $E = 1$, $\nu = 1/3$, thickness $t = 1$.
//! - Converged reference vertical tip deflection at the midpoint of the loaded right edge
//!   $(48, 52)$: $u_y = 23.9642$.
//!
//! Each element family is verified at two or more mesh levels, checking monotonic convergence
//! toward $23.9642$ and agreement at the finest mesh (Q4 1 %, Hexa 8 2 %, Q8 and Hexa 20 0.6 %,
//! Reissner shell 0.2 %). Bilinear Q4 and trilinear Hexa 8 exhibit classical membrane shear stiffening
//! on coarse meshes and converge smoothly under refinement (observed 0.61 % and 1.22 % at the finest
//! mesh); quadratic Q8 and Hexa 20 reach 0.34 % and 0.35 % at 8x8, the Reissner shell 0.05 % at h = 4.
//! The error ratio between the two meshes of Q8 and Hexa 20 must fall below one half (observed 0.31, 0.32).

use crate::common::*;
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{BlendOptions, ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::{Solid2d, fix_nodes, solve_dirichlet};

const COOK_REF_UY: f64 = 23.9642;
const E: f64 = 1.0;
const NU: f64 = 1.0 / 3.0;
const THICK: f64 = 1.0;

/// Builds a structured `n x n` 2D quadrilateral mesh (Q4 or Q8) of Cook's tapered panel and solves
/// the plane-stress problem via `omp::pde::solid::Solid2d`, returning the vertical deflection at
/// the midpoint of the right edge `(48, 52)`.
fn run_cook_2d(kind: ElemKind, n: usize) -> f64 {
    assert!(n % 2 == 0 && n >= 2, "even n places a corner node exactly at (48, 52)");
    let rhos = uniform(0.0, 1.0, n);
    let ts = uniform(0.0, 1.0, n);
    let left = |t: f64| [0.0, 44.0 * t];
    let right = |t: f64| [48.0, 44.0 + 16.0 * t];
    let mesh = Mesh2d::blended(&left, &right, &ts, &rhos, kind, BlendOptions::default());

    let solid = Solid2d::new(mesh, vec![iso_plane(E, NU, PlaneKind::Stress)], THICK);
    let k = solid.stiffness();

    let right_edges = solid.mesh.edges_where(|p| (p[0] - 48.0).abs() < 1e-9);
    let f = solid.edge_load(&right_edges, &|_x, _nrm| [0.0, 1.0 / 16.0]);

    let clamped: Vec<usize> =
        solid.mesh.nodes.iter().enumerate().filter(|(_, p)| p[0].abs() < 1e-9).map(|(idx, _)| idx).collect();
    let fixed = fix_nodes(&clamped, None, 0.0);
    let u = solve_dirichlet(solid.ndof(), &k, &f, &fixed, true).expect("Cook 2D linear solve");

    let mid_node = solid
        .mesh
        .nodes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let da = (a[0] - 48.0).hypot(a[1] - 52.0);
            let db = (b[0] - 48.0).hypot(b[1] - 52.0);
            da.total_cmp(&db)
        })
        .map(|(idx, _)| idx)
        .expect("mid-tip node");
    let p_mid = solid.mesh.nodes[mid_node];
    assert!((p_mid[0] - 48.0).hypot(p_mid[1] - 52.0) < 1e-9, "expected node at (48, 52), got {p_mid:?}");
    u[2 * mid_node + 1]
}

/// Writes a structured `n x n x 1` Gmsh v2.2 mesh of Cook's tapered panel (`z` in `[0, 1]`) for
/// either `Hex8` (element type 5) or `Hex20` (element type 17).
fn write_cook_hex_msh(path: &str, n: usize, quadratic: bool) {
    let (na, nb, nc) = (2 * n, 2 * n, 2usize);
    let nid = |a: usize, b: usize, c: usize| (a * (nb + 1) + b) * (nc + 1) + c + 1;
    let n_nodes = (na + 1) * (nb + 1) * (nc + 1);

    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for a in 0..=na {
        let xi = a as f64 / na as f64;
        let x = 48.0 * xi;
        let y0 = 44.0 * xi;
        let h = 44.0 - 28.0 * xi;
        for b in 0..=nb {
            let eta = b as f64 / nb as f64;
            let y = y0 + h * eta;
            for c in 0..=nc {
                let z = THICK * c as f64 / nc as f64;
                s += &format!("{} {x:.15e} {y:.15e} {z:.15e}\n", nid(a, b, c));
            }
        }
    }
    s += "$EndNodes\n";

    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let hex20_edges =
        [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];

    let mut elems: Vec<(u32, Vec<usize>)> = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let cell: Vec<[usize; 3]> =
                corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * d[2]]).collect();
            let mut vs: Vec<usize> = cell.iter().map(|p| nid(p[0], p[1], p[2])).collect();
            if quadratic {
                vs.extend(hex20_edges.iter().map(|&(p, q)| {
                    let m = mid(cell[p], cell[q]);
                    nid(m[0], m[1], m[2])
                }));
                elems.push((17, vs));
            } else {
                elems.push((5, vs));
            }
        }
    }
    s += &format!("$Elements\n{}\n", elems.len());
    for (idx, (t, vs)) in elems.iter().enumerate() {
        let joined = vs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
        s += &format!("{} {t} 2 0 1 {joined}\n", idx + 1);
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write Cook hex mesh");
}

fn add_dof_support(bld: &mut B, name: &str, part: u32, area: &str, mask: [bool; 6], y: f32) {
    let prm: Vec<(&str, Value)> =
        ["cx", "cy", "cz", "crx", "cry", "crz"].iter().zip(mask).map(|(k, v)| (*k, b(v))).collect();
    let sp = bld.add("fixed_support", name, 100.0, y, &prm);
    bld.con(sp, "to", part, area);
}

fn run_cook_hex(element: &str, quadratic: bool, n_div: usize) -> f64 {
    let tag = if quadratic { "hex20" } else { "hex8" };
    let path = std::env::temp_dir()
        .join(format!("omp_cook_{}_{tag}_{n_div}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_cook_hex_msh(&path, n_div, quadratic);

    let mut bld = B::new("Cook membrane solid", "");
    let panel = bld.add(
        "fe_solid",
        "Panel",
        300.0,
        100.0,
        &[("element", ch(element)), ("E", n(E)), ("nu", n(NU)), ("rho", n(1.0)), ("gravity", b(false))],
    );
    bld.set_fe(
        panel,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("root", [0.0, 22.0, 0.5], [1.0, 0.0, 0.0]),
                plane_area("z0", [24.0, 30.0, 0.0], [0.0, 0.0, 1.0]),
                plane_area("tip", [48.0, 52.0, 0.5], [1.0, 0.0, 0.0]),
                near_area("mid_tip", [48.0, 52.0, 0.0]),
            ],
        },
    );
    add_dof_support(&mut bld, "Root", panel, "root", [true, true, false, false, false, false], 60.0);
    add_dof_support(&mut bld, "PlaneZ", panel, "z0", [false, false, true, false, false, false], 140.0);
    let ld = bld.add(
        "force",
        "Shear",
        500.0,
        100.0,
        &[("dir", v3(0.0, 1.0, 0.0)), ("distribute", ch("Total (split equally)"))],
    );
    bld.con(ld, "to", panel, "tip");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);
    last(&r, "Panel", "mid_tip displacement y")
}

fn run_cook_shell(size: f64) -> f64 {
    let mut bld = B::new("Cook membrane shell", "");
    let panel = bld.add(
        "fe_shell",
        "Panel",
        300.0,
        100.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("size", n(size)),
            ("min_size", n(size)),
            ("t", n(THICK)),
            ("E", n(E)),
            ("nu", n(NU)),
            ("rho", n(1.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        panel,
        shell(
            vec![union(Shape::Polygon { pts: vec![[0.0, 0.0], [48.0, 44.0], [48.0, 60.0], [0.0, 44.0]] })],
            vec![
                plane_area("root", [0.0, 22.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("tip", [48.0, 52.0, 0.0], [1.0, 0.0, 0.0]),
                near_area("mid_tip", [48.0, 52.0, 0.0]),
                all_area("all"),
            ],
        ),
    );
    add_dof_support(&mut bld, "Root", panel, "root", [true, true, true, true, true, true], 60.0);
    add_dof_support(&mut bld, "PlaneZ", panel, "all", [false, false, true, true, true, false], 140.0);
    let ld = bld.add(
        "force",
        "Shear",
        500.0,
        100.0,
        &[("dir", v3(0.0, 1.0, 0.0)), ("distribute", ch("Total (split equally)"))],
    );
    bld.con(ld, "to", panel, "tip");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    last(&r, "Panel", "mid_tip displacement y")
}

#[test]
fn cook_membrane_2d_q4_and_q8() {
    // Bilinear Q4: exhibits classic shear stiffening at coarse grids and converges monotonically.
    let q4_8 = run_cook_2d(ElemKind::Q4, 8);
    let q4_16 = run_cook_2d(ElemKind::Q4, 16);
    let q4_32 = run_cook_2d(ElemKind::Q4, 32);
    let e4: Vec<f64> = [q4_8, q4_16, q4_32].iter().map(|&u| rel(u, COOK_REF_UY)).collect();
    println!(
        "Cook 2D Q4: 8x8 = {q4_8:.4} ({:.2}%), 16x16 = {q4_16:.4} ({:.2}%), 32x32 = {q4_32:.4} ({:.2}%)",
        e4[0] * 100.0,
        e4[1] * 100.0,
        e4[2] * 100.0
    );
    assert!(e4[1] < e4[0] && e4[2] < e4[1], "Q4 error must decrease monotonically: {e4:?}");
    // 1 % tolerance at 32x32: remaining O(h^2) shear-locking error of bilinear Q4 (observed 0.61 %).
    assert!(e4[2] < 0.01, "Cook 2D Q4 32x32: got {q4_32:.4} vs {COOK_REF_UY} (rel_err = {:.4})", e4[2]);

    // Serendipity Q8: nearly locking-free, reaches < 0.5 % by 8x8.
    let q8_4 = run_cook_2d(ElemKind::Q8, 4);
    let q8_8 = run_cook_2d(ElemKind::Q8, 8);
    let e8 = [rel(q8_4, COOK_REF_UY), rel(q8_8, COOK_REF_UY)];
    println!("Cook 2D Q8: 4x4 = {q8_4:.4} ({:.2}%), 8x8 = {q8_8:.4} ({:.2}%)", e8[0] * 100.0, e8[1] * 100.0);
    measure("cook_q8_err_ratio", e8[1], e8[0]);
    // observed error ratio 0.314 on halving h (second-order-or-better convergence)
    assert!(e8[1] < 0.5 * e8[0], "Q8 error must fall below half on refinement: {e8:?}");
    assert!(e8[1] < 0.006, "Cook 2D Q8 8x8: got {q8_8:.4} vs {COOK_REF_UY} (rel_err = {:.4})", e8[1]);
}

#[test]
fn cook_membrane_3d_hexa_and_shell() {
    // 3D trilinear Hexa 8: converges monotonically toward 23.9642 (observed 21.82 -> 23.35 -> ~23.70).
    let h8_8 = run_cook_hex("Hexa 8 (corotational)", false, 8);
    let h8_16 = run_cook_hex("Hexa 8 (corotational)", false, 16);
    let h8_24 = run_cook_hex("Hexa 8 (corotational)", false, 24);
    let eh8 = [rel(h8_8, COOK_REF_UY), rel(h8_16, COOK_REF_UY), rel(h8_24, COOK_REF_UY)];
    println!(
        "Cook Hexa 8: 8x8 = {h8_8:.4} ({:.2}%), 16x16 = {h8_16:.4} ({:.2}%), 24x24 = {h8_24:.4} ({:.2}%)",
        eh8[0] * 100.0,
        eh8[1] * 100.0,
        eh8[2] * 100.0
    );
    assert!(eh8[1] < eh8[0] && eh8[2] < eh8[1], "Hexa 8 error must decrease monotonically: {eh8:?}");
    // 2 % tolerance at 24x24 (observed 1.22 %): trilinear Hexa 8 shear stiffening + equal-nodal load distribution.
    assert!(eh8[2] < 0.02, "Cook Hexa 8 24x24: got {h8_24:.4} vs {COOK_REF_UY} (rel_err = {:.4})", eh8[2]);

    // 3D quadratic Hexa 20: converges rapidly (observed 23.70 at 4x4, 23.88 at 8x8).
    let h20_4 = run_cook_hex("Hexa 20 (corotational)", true, 4);
    let h20_8 = run_cook_hex("Hexa 20 (corotational)", true, 8);
    let eh20 = [rel(h20_4, COOK_REF_UY), rel(h20_8, COOK_REF_UY)];
    println!(
        "Cook Hexa 20: 4x4 = {h20_4:.4} ({:.2}%), 8x8 = {h20_8:.4} ({:.2}%)",
        eh20[0] * 100.0,
        eh20[1] * 100.0
    );
    measure("cook_hex20_err_ratio", eh20[1], eh20[0]);
    // observed error ratio 0.318
    assert!(eh20[1] < 0.5 * eh20[0], "Hexa 20 error must fall below half on refinement: {eh20:?}");
    assert!(eh20[1] < 0.006, "Cook Hexa 20 8x8: got {h20_8:.4} vs {COOK_REF_UY} (rel_err = {:.4})", eh20[1]);

    // Reissner 4-node shell: unstructured quad-dominant panel mesh (size 8 -> 4 -> 2).
    let sh_8 = run_cook_shell(8.0);
    let sh_4 = run_cook_shell(4.0);
    let sh_2 = run_cook_shell(2.0);
    let esh = [rel(sh_8, COOK_REF_UY), rel(sh_4, COOK_REF_UY), rel(sh_2, COOK_REF_UY)];
    println!(
        "Cook Reissner shell: h=8 = {sh_8:.4} ({:.2}%), h=4 = {sh_4:.4} ({:.2}%), h=2 = {sh_2:.4} ({:.2}%)",
        esh[0] * 100.0,
        esh[1] * 100.0,
        esh[2] * 100.0
    );
    // 0.2 % tolerance (observed 0.05 % and 0.09 %): unstructured quad mesh + equal-nodal load distribution on
    // the right edge; the h = 8 mesh (1.78 %) is not asserted.
    assert!(esh[1] < 0.002, "Cook Reissner h=4: got {sh_4:.4} vs {COOK_REF_UY} (rel_err = {:.4})", esh[1]);
    assert!(esh[2] < 0.002, "Cook Reissner h=2: got {sh_2:.4} vs {COOK_REF_UY} (rel_err = {:.4})", esh[2]);
}
