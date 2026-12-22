//! MacNeal–Harder (1985) beam benchmark suite: straight, curved, and twisted cantilevers under
//! membrane extension, in-plane bending, out-of-plane bending, and twist.
//!
//! Reference: R. H. MacNeal and R. L. Harder, "A proposed standard set of problems to test finite
//! element accuracy", *Finite Elements in Analysis and Design*, 1(1):3–20, 1985, Table 2.
//!
//! - **Straight cantilever beam**: $L = 6.0$, depth $h = 0.2$, thickness $t = 0.1$,
//!   $E = 1.0 \times 10^7$, $\nu = 0.3$, clamped at $x = 0$, unit tip loads at $x = 6.0$:
//!   extension $u_x = 3.0 \times 10^{-5}$, in-plane shear $u_y = 0.1081$, out-of-plane shear
//!   $u_z = 0.4321$, twist (unit torque $M_x = 1.0$, clamped warping at root)
//!   $\theta_x = 0.03208\,\text{rad}$ (edge $u_z = 0.003208$).
//! - **Curved cantilever beam**: $90^\circ$ circular arc, $R_i = 4.12$, $R_o = 4.32$
//!   ($R_m = 4.22$, $h = 0.2$), $t = 0.1$, $E = 1.0 \times 10^7$, $\nu = 0.25$, unit tip loads:
//!   in-plane radial $u_y = 0.08734$ (1D centerline Castigliano $0.08853$), out-of-plane
//!   $u_z = 0.5022$ (1D Castigliano $0.5005$).
//! - **Twisted cantilever beam**: $L = 12.0$, width $b = 1.1$, thickness $t = 0.32$, linear
//!   $90^\circ$ twist from root ($x = 0$, width along $y$) to tip ($x = 12$, width along $z$),
//!   $E = 2.9 \times 10^7$, $\nu = 0.22$, unit tip loads: in-plane at tip ($F_z = 1.0$)
//!   $u_z = 0.005424$, out-of-plane at tip ($F_y = 1.0$) $u_y = 0.001754$.
//!
//! Known limitations (observed errors at the finest mesh; the bounds sit 1.1x to 2x above them):
//! - Curved beam, 3D solids (`Hexa 20`, `Tet 10`): in-plane error below 0.3 % (observed 0.007 % and 0.12 %);
//!   out-of-plane tip deflection is 3.3 % (Hexa 20) and 4.6 % (Tet 10) low, accepted up to 5 %. The error halves
//!   from the 6x1x1 to the 12x2x1 mesh (7.0 -> 3.3 %, 10.3 -> 4.6 %), so it is discretisation, which the ratio check
//!   below enforces, and not the warping restraint of the clamped root.
//! - Twisted beam shells: `Reissner shell (4-node)` is 7.2 % / 6.9 % low (in-plane / out-of-plane) and
//!   `BST thin shell` 7.5 % low out-of-plane at 24x4, from 19 / 20 % and 16 % at 12x2 (`tri_to_quad` kite elements and
//!   constant-strain membrane stiffening on the pre-twisted surface). The bound is 9 %, and the error must fall to
//!   below 0.6 of the coarse-mesh error. The ANCF elements are within 1 % (observed 0.4 to 1.0 %).

use crate::common::*;
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Copy)]
enum SolidKind {
    Hex20,
    Tet10,
}

fn write_mapped_msh(
    path: &str,
    kind: SolidKind,
    nx: usize,
    ny: usize,
    nz: usize,
    map: impl Fn(f64, f64, f64) -> [f64; 3],
) {
    let (na, nb, nc) = (2 * nx, 2 * ny, 2 * nz);
    let nid = |a: usize, b: usize, c: usize| (a * (nb + 1) + b) * (nc + 1) + c + 1;
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", (na + 1) * (nb + 1) * (nc + 1));
    for a in 0..=na {
        for b in 0..=nb {
            for c in 0..=nc {
                let p = map(a as f64 / na as f64, b as f64 / nb as f64, c as f64 / nc as f64);
                s += &format!("{} {:.15e} {:.15e} {:.15e}\n", nid(a, b, c), p[0], p[1], p[2]);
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
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let cell: Vec<[usize; 3]> =
                    corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * (k + d[2])]).collect();
                match kind {
                    SolidKind::Hex20 => {
                        let mut vs: Vec<usize> = cell.iter().map(|p| nid(p[0], p[1], p[2])).collect();
                        vs.extend(hex20_edges.iter().map(|&(p, q)| {
                            let m = mid(cell[p], cell[q]);
                            nid(m[0], m[1], m[2])
                        }));
                        elems.push((17, vs));
                    }
                    SolidKind::Tet10 => {
                        for t in tet_split {
                            let q: Vec<[usize; 3]> = t.iter().map(|&idx| cell[idx]).collect();
                            let mut vs: Vec<usize> = q.iter().map(|p| nid(p[0], p[1], p[2])).collect();
                            vs.extend(tet10_edges.iter().map(|&(p, r)| {
                                let m = mid(q[p], q[r]);
                                nid(m[0], m[1], m[2])
                            }));
                            elems.push((11, vs));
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
    std::fs::write(path, s).expect("write mapped beam mesh");
}

fn write_grid_obj(path: &str, nu: usize, nv: usize, map: impl Fn(f64, f64) -> [f64; 3]) {
    let mut s = String::new();
    for i in 0..=nu {
        for j in 0..=nv {
            let p = map(i as f64 / nu as f64, j as f64 / nv as f64);
            s += &format!("v {:.15e} {:.15e} {:.15e}\n", p[0], p[1], p[2]);
        }
    }
    let vid = |i: usize, j: usize| i * (nv + 1) + j + 1;
    for i in 0..nu {
        for j in 0..nv {
            let (a, b, c, d) = (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1));
            if (i + j) % 2 == 0 {
                s += &format!("f {a} {b} {c}\nf {a} {c} {d}\n");
            } else {
                s += &format!("f {a} {b} {d}\nf {b} {c} {d}\n");
            }
        }
    }
    std::fs::write(path, s).expect("write shell grid obj");
}

fn run_solid_tip(
    msh_path: &str,
    element: &str,
    e_mod: f64,
    nu: f64,
    root: Area,
    tip: Area,
    load: [f64; 3],
    ch_name: &str,
) -> f64 {
    let mut bld = B::new("MH solid beam", "");
    let bm = bld.add(
        "fe_solid",
        "Beam",
        300.0,
        100.0,
        &[("element", ch(element)), ("E", n(e_mod)), ("nu", n(nu)), ("rho", n(7800.0)), ("gravity", b(false))],
    );
    bld.set_fe(
        bm,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: msh_path.into(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![root, tip],
        },
    );
    bld.fix(bm, "root", 100.0, 100.0);
    let fl = bld.add(
        "force",
        "TipLoad",
        500.0,
        100.0,
        &[("dir", v3(load[0], load[1], load[2])), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(fl, "to", bm, "tip");
    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    last(&r, "Beam", ch_name)
}

fn run_shell_obj_tip(
    obj_path: &str,
    element: &str,
    e_mod: f64,
    nu: f64,
    t: f64,
    root: Area,
    tip: Area,
    load: [f64; 3],
    ch_name: &str,
) -> f64 {
    let mut bld = B::new("MH shell beam", "");
    let bm = bld.add(
        "fe_shell",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(1e6)),
            ("min_size", n(1e6)),
            ("t", n(t)),
            ("E", n(e_mod)),
            ("nu", n(nu)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bm,
        FePart {
            dim: PartDim::Shell,
            features: vec![u(Shape::ShellMesh { path: obj_path.into(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![root, tip],
        },
    );
    bld.fix(bm, "root", 100.0, 100.0);
    let fl = bld.add(
        "force",
        "TipLoad",
        500.0,
        100.0,
        &[("dir", v3(load[0], load[1], load[2])), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(fl, "to", bm, "tip");
    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    last(&r, "Beam", ch_name)
}

#[test]
fn macneal_harder_straight_beam() {
    let (l, h, t, e_mod, nu) = (6.0f64, 0.2f64, 0.1f64, 1.0e7f64, 0.3f64);
    let (ref_ext, ref_in, ref_out, ref_twist) = (3.0e-5, 0.1081, 0.4321, 0.03208);

    // 1. Quadratic 3D solids (Hexa 20, Tetra 10): 2 mesh levels, < 2 % at finest mesh.
    for (element, kind, tag) in [
        ("Hexa 20 (corotational)", SolidKind::Hex20, "hex20"),
        ("Tetra 10 (corotational)", SolidKind::Tet10, "tet10"),
    ] {
        let mut errs_in = Vec::new();
        let mut errs_out = Vec::new();
        for (nx, ny, nz) in [(6, 1, 1), (12, 2, 1)] {
            let path = std::env::temp_dir()
                .join(format!("omp_mh_straight_{}_{tag}_{nx}.msh", std::process::id()))
                .to_string_lossy()
                .to_string();
            write_mapped_msh(&path, kind, nx, ny, nz, |u, v, w| [l * u, (v - 0.5) * h, (w - 0.5) * t]);
            let root = || plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]);
            let tip = || plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]);
            let ux = run_solid_tip(&path, element, e_mod, nu, root(), tip(), [1.0, 0.0, 0.0], "tip mean displacement x");
            let uy = run_solid_tip(&path, element, e_mod, nu, root(), tip(), [0.0, 1.0, 0.0], "tip mean displacement y");
            let uz = run_solid_tip(&path, element, e_mod, nu, root(), tip(), [0.0, 0.0, 1.0], "tip mean displacement z");
            println!(
                "MH straight {element} {nx}x{ny}x{nz}: ux={ux:.5e} ({:+.2}%), uy={uy:.5} ({:+.2}%), uz={uz:.5} ({:+.2}%)",
                (ux / ref_ext - 1.0) * 100.0,
                (uy / ref_in - 1.0) * 100.0,
                (uz / ref_out - 1.0) * 100.0,
            );
            assert_rel_close(ux, ref_ext, 0.01, &format!("{element} {nx} extension"));
            measure(&format!("straight_in_{tag}_{nx}"), uy, ref_in);
            measure(&format!("straight_out_{tag}_{nx}"), uz, ref_out);
            errs_in.push(rel(uy, ref_in));
            errs_out.push(rel(uz, ref_out));

            // Twist load case (unit torque M_x = 1 via force couple F_z = +-5 at y = +-0.1) on finest Hexa 20.
            if matches!(kind, SolidKind::Hex20) && nx == 12 {
                let mut bld = B::new("MH straight twist", "");
                let bm = bld.add(
                    "fe_solid",
                    "Beam",
                    300.0,
                    100.0,
                    &[("element", ch(element)), ("E", n(e_mod)), ("nu", n(nu)), ("rho", n(7800.0)), ("gravity", b(false))],
                );
                bld.set_fe(
                    bm,
                    FePart {
                        dim: PartDim::Solid,
                        features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                        plane: Plane::default(),
                        areas: vec![
                            root(),
                            box_area("tip_p", [l - 1e-3, 0.5 * h - 1e-3, -0.6 * t], [l + 1e-3, 0.5 * h + 1e-3, 0.6 * t]),
                            box_area("tip_m", [l - 1e-3, -0.5 * h - 1e-3, -0.6 * t], [l + 1e-3, -0.5 * h + 1e-3, 0.6 * t]),
                        ],
                    },
                );
                bld.fix(bm, "root", 100.0, 100.0);
                let fp = bld.add("force", "Fp", 500.0, 60.0, &[("dir", v3(0.0, 0.0, 5.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
                let fm = bld.add("force", "Fm", 500.0, 140.0, &[("dir", v3(0.0, 0.0, -5.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
                bld.con(fp, "to", bm, "tip_p");
                bld.con(fm, "to", bm, "tip_m");
                let mut prj = bld.p;
                static_study(&mut prj);
                prj.study.static_nonlinear = false;
                let r = run(&prj, 0);
                let edge_uz = last(&r, "Beam", "tip_p mean displacement z");
                let rot_x = edge_uz / (0.5 * h);
                println!("MH straight {element} twist: rot_x = {rot_x:.5} rad (ref {ref_twist}, {:+.2}%)", (rot_x / ref_twist - 1.0) * 100.0);
                assert_rel_close(rot_x, ref_twist, 0.02, "MH straight Hexa 20 twist");
            }
            let _ = std::fs::remove_file(&path);
        }
        assert!(errs_in[1] < errs_in[0] && errs_out[1] < errs_out[0], "{element}: bending error not decreasing");
        assert!(errs_in[1] < 0.02, "{element}: in-plane shear err {:.4} >= 2 %", errs_in[1]);
        assert!(errs_out[1] < 0.02, "{element}: out-of-plane shear err {:.4} >= 2 %", errs_out[1]);
    }

    // 2. Planar rectangular shells: structured Rect mesh (size 0.1 = 60 x 2 elements).
    for element in ["ANCF shell 3423 (4-node)", "Reissner shell (4-node)", "BST thin shell (triangle)"] {
        let solve = |load: [f64; 3], ch_name: &str| -> f64 {
            let mut bld = B::new("MH straight shell", "");
            let sh = bld.add(
                "fe_shell",
                "Beam",
                300.0,
                100.0,
                &[
                    ("element", ch(element)),
                    ("size", n(0.1)),
                    ("min_size", n(0.1)),
                    ("t", n(t)),
                    ("E", n(e_mod)),
                    ("nu", n(nu)),
                    ("rho", n(7800.0)),
                    ("gravity", b(false)),
                ],
            );
            bld.set_fe(
                sh,
                shell(
                    vec![u(Shape::Rect { center: [0.5 * l, 0.0], size: [l, h], angle: 0.0 })],
                    vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
                ),
            );
            bld.fix(sh, "root", 100.0, 100.0);
            let fl = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(load[0], load[1], load[2])), ("fn", f(FnSpec::Const { v: 1.0 }))]);
            bld.con(fl, "to", sh, "tip");
            let mut prj = bld.p;
            static_study(&mut prj);
            prj.study.static_nonlinear = false;
            last(&run(&prj, 0), "Beam", ch_name)
        };
        let ux = solve([1.0, 0.0, 0.0], "tip mean displacement x");
        let uz = solve([0.0, 0.0, 1.0], "tip mean displacement z");
        assert_rel_close(ux, ref_ext, 0.01, &format!("{element} extension"));
        assert_rel_close(uz, ref_out, 0.01, &format!("{element} out-of-plane bending"));
        if element == "ANCF shell 3423 (4-node)" {
            let uy = solve([0.0, 1.0, 0.0], "tip mean displacement y");
            assert_rel_close(uy, ref_in, 0.01, "ANCF 3423 in-plane bending");
        }
    }
}

#[test]
fn macneal_harder_curved_beam() {
    let (ri, ro, t, e_mod, nu) = (4.12f64, 4.32f64, 0.1f64, 1.0e7f64, 0.25f64);
    let rm = 0.5 * (ri + ro);
    let h = ro - ri;
    let (ref_in, ref_out) = (0.08734, 0.5022);

    // 1. Quadratic 3D solids (Hexa 20, Tetra 10): 2 mesh levels.
    for (element, kind, tag) in [
        ("Hexa 20 (corotational)", SolidKind::Hex20, "hex20"),
        ("Tetra 10 (corotational)", SolidKind::Tet10, "tet10"),
    ] {
        let mut errs_in = Vec::new();
        let mut errs_out = Vec::new();
        for (nu_g, nv_g, nw_g) in [(6, 1, 1), (12, 2, 1)] {
            let path = std::env::temp_dir()
                .join(format!("omp_mh_curved_{}_{tag}_{nu_g}.msh", std::process::id()))
                .to_string_lossy()
                .to_string();
            write_mapped_msh(&path, kind, nu_g, nv_g, nw_g, |u, v, w| {
                let th = FRAC_PI_2 * u;
                let r = ri + h * v;
                [r * th.cos(), r * th.sin(), (w - 0.5) * t]
            });
            let root = || plane_area("root", [0.0; 3], [0.0, 1.0, 0.0]);
            let tip = || plane_area("tip", [0.0; 3], [1.0, 0.0, 0.0]);
            let uy = run_solid_tip(&path, element, e_mod, nu, root(), tip(), [0.0, 1.0, 0.0], "tip mean displacement y");
            let uz = run_solid_tip(&path, element, e_mod, nu, root(), tip(), [0.0, 0.0, 1.0], "tip mean displacement z");
            let _ = std::fs::remove_file(&path);
            println!(
                "MH curved {element} {nu_g}x{nv_g}x{nw_g}: in={uy:.6} ({:+.2}%), out={uz:.6} ({:+.2}%)",
                (uy / ref_in - 1.0) * 100.0,
                (uz / ref_out - 1.0) * 100.0,
            );
            measure(&format!("curved_in_{tag}_{nu_g}"), uy, ref_in);
            measure(&format!("curved_out_{tag}_{nu_g}"), uz, ref_out);
            errs_in.push(rel(uy, ref_in));
            errs_out.push(rel(uz, ref_out));
        }
        assert!(errs_in[1] < errs_in[0] && errs_out[1] < errs_out[0], "{element}: curved beam error not decreasing");
        // observed 0.007 % (Hexa 20) and 0.12 % (Tet 10) at the finest mesh
        assert!(errs_in[1] < 0.003, "{element}: curved in-plane err {:.4} >= 0.3 %", errs_in[1]);
        // out-of-plane: observed 3.3 % (Hexa 20) / 4.6 % (Tet 10), halving with refinement (ratio 0.47 / 0.45)
        assert!(errs_out[1] < 0.6 * errs_out[0], "{element}: curved out-of-plane error ratio {:.3}", errs_out[1] / errs_out[0]);
        assert!(errs_out[1] < 0.05, "{element}: curved out-of-plane err {:.4} >= 5 %", errs_out[1]);
    }

    // 2. 1D structural beams (Euler, IGA Cosserat rod, Tapered Timoshenko) vs Castigliano & MacNeal-Harder.
    let g = e_mod / (2.0 * (1.0 + nu));
    let iz = t * h.powi(3) / 12.0;
    let iy = h * t.powi(3) / 12.0;
    let j_sv = h * t.powi(3) * (1.0 / 3.0 - 0.210 * (t / h) * (1.0 - (t / h).powi(4) / 12.0));
    let cast_in = FRAC_PI_2 * 0.5 * rm.powi(3) / (e_mod * iz);
    let cast_out = FRAC_PI_2 * 0.5 * rm.powi(3) / (e_mod * iy) + (3.0 * FRAC_PI_2 * 0.5 - 2.0) * rm.powi(3) / (g * j_sv);
    for element in ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam"] {
        let solve_line = |load: [f64; 3], ch_name: &str| -> f64 {
            let mut bld = B::new("MH curved line", "");
            let bm = bld.add(
                "fe_line",
                "Beam",
                300.0,
                100.0,
                &[
                    ("element", ch(element)),
                    ("size", n(0.3)),
                    ("min_size", n(0.3)),
                    ("wy", n(t)),
                    ("wz", n(h)),
                    ("ydir", v3(0.0, 0.0, 1.0)),
                    ("E", n(e_mod)),
                    ("nu", n(nu)),
                    ("rho", n(7800.0)),
                    ("gravity", b(false)),
                ],
            );
            bld.set_fe(
                bm,
                FePart {
                    dim: PartDim::Line,
                    features: vec![u(Shape::Arc {
                        center: [0.0; 3],
                        start: [rm, 0.0, 0.0],
                        axis: [0.0, 0.0, 1.0],
                        angle: 90.0,
                    })],
                    plane: Plane::default(),
                    areas: vec![near_area("root", [rm, 0.0, 0.0]), near_area("tip", [0.0, rm, 0.0])],
                },
            );
            bld.fix(bm, "root", 100.0, 100.0);
            let fl = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(load[0], load[1], load[2])), ("fn", f(FnSpec::Const { v: 1.0 }))]);
            bld.con(fl, "to", bm, "tip");
            let mut prj = bld.p;
            static_study(&mut prj);
            prj.study.static_nonlinear = false;
            last(&run(&prj, 0), "Beam", ch_name)
        };
        let uy = solve_line([0.0, 1.0, 0.0], "tip displacement y");
        let uz = solve_line([0.0, 0.0, 1.0], "tip displacement z");
        println!("MH curved line {element}: in={uy:.6} (Castigliano {cast_in:.6}), out={uz:.6} (Castigliano {cast_out:.6})");
        assert_rel_close(uy, cast_in, 0.005, &format!("{element} curved in-plane vs Castigliano"));
        assert_rel_close(uz, cast_out, 0.005, &format!("{element} curved out-of-plane vs Castigliano"));
        assert_rel_close(uy, ref_in, 0.02, &format!("{element} curved in-plane vs MacNeal-Harder"));
        assert_rel_close(uz, ref_out, 0.01, &format!("{element} curved out-of-plane vs MacNeal-Harder"));
    }

    // 3. ANCF 3423 shell on curved strip (12x2): in-plane matches within 1 %.
    let obj = std::env::temp_dir()
        .join(format!("omp_mh_curved_sh_{}.obj", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_grid_obj(&obj, 12, 2, |u, v| {
        let th = FRAC_PI_2 * u;
        let r = ri + h * v;
        [r * th.cos(), r * th.sin(), 0.0]
    });
    let uy_sh = run_shell_obj_tip(
        &obj,
        "ANCF shell 3423 (4-node)",
        e_mod,
        nu,
        t,
        plane_area("root", [0.0; 3], [0.0, 1.0, 0.0]),
        plane_area("tip", [0.0; 3], [1.0, 0.0, 0.0]),
        [0.0, 1.0, 0.0],
        "tip mean displacement y",
    );
    let _ = std::fs::remove_file(&obj);
    assert_rel_close(uy_sh, ref_in, 0.01, "ANCF 3423 curved beam in-plane");
}

#[test]
fn macneal_harder_twisted_beam() {
    let (l, b_w, t, e_mod, nu) = (12.0f64, 1.1f64, 0.32f64, 29.0e6f64, 0.22f64);
    let (ref_in_tip, ref_out_tip) = (0.005424, 0.001754);

    let twist = |u: f64, v: f64, w: f64| -> [f64; 3] {
        let x = l * u;
        let th = FRAC_PI_2 * u;
        let ly = (v - 0.5) * b_w;
        let lz = (w - 0.5) * t;
        [x, ly * th.cos() - lz * th.sin(), ly * th.sin() + lz * th.cos()]
    };
    let root = || plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]);
    let tip = || plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]);

    // 1. Quadratic 3D solids (Hexa 20, Tetra 10): 2 mesh levels, < 2 % at finest mesh.
    for (element, kind, tag) in [
        ("Hexa 20 (corotational)", SolidKind::Hex20, "hex20"),
        ("Tetra 10 (corotational)", SolidKind::Tet10, "tet10"),
    ] {
        let mut ez = Vec::new();
        let mut ey = Vec::new();
        for (nx, ny, nz) in [(6, 2, 1), (12, 2, 1)] {
            let path = std::env::temp_dir()
                .join(format!("omp_mh_twist_{}_{tag}_{nx}.msh", std::process::id()))
                .to_string_lossy()
                .to_string();
            write_mapped_msh(&path, kind, nx, ny, nz, twist);
            let uz = run_solid_tip(&path, element, e_mod, nu, root(), tip(), [0.0, 0.0, 1.0], "tip mean displacement z");
            let uy = run_solid_tip(&path, element, e_mod, nu, root(), tip(), [0.0, 1.0, 0.0], "tip mean displacement y");
            let _ = std::fs::remove_file(&path);
            println!(
                "MH twisted solid {element} {nx}x{ny}x{nz}: uz={uz:.6} ({:+.2}%), uy={uy:.6} ({:+.2}%)",
                (uz / ref_in_tip - 1.0) * 100.0,
                (uy / ref_out_tip - 1.0) * 100.0,
            );
            ez.push(rel(uz, ref_in_tip));
            ey.push(rel(uy, ref_out_tip));
        }
        assert!(ez[1] < ez[0] && ey[1] < ey[0], "{element}: twisted beam error not decreasing");
        assert!(ez[1] < 0.02, "{element}: twisted tip in-plane err {:.4} >= 2 %", ez[1]);
        assert!(ey[1] < 0.02, "{element}: twisted tip out-of-plane err {:.4} >= 2 %", ey[1]);
    }

    // 2. Shells: ANCF 3423 and ANCF 3833 hit < 2 % on both load cases; Reissner and BST
    //    demonstrate monotonic convergence under mesh refinement.
    for (element, meshes, tol_z, tol_y) in [
        ("ANCF shell 3423 (4-node)", vec![(12, 2), (24, 4)], 0.015, 0.015),
        ("ANCF shell 3833 (8-node)", vec![(12, 2)], 0.015, 0.015),
        // Reissner 4-node and BST triangle converge monotonically toward reference on the
        // pre-twisted surface (tri_to_quad kite quads / CST membrane stiffening -> ~7 % at 24x4).
        ("Reissner shell (4-node)", vec![(12, 2), (24, 4)], 0.09, 0.09),
        ("BST thin shell (triangle)", vec![(12, 2), (24, 4)], 0.01, 0.09),
    ] {
        let mut ez = Vec::new();
        let mut ey = Vec::new();
        for (nu_g, nv_g) in meshes {
            let obj = std::env::temp_dir()
                .join(format!("omp_mh_twist_sh_{}_{nu_g}_{nv_g}.obj", std::process::id()))
                .to_string_lossy()
                .to_string();
            write_grid_obj(&obj, nu_g, nv_g, |u, v| twist(u, v, 0.5));
            let uz = run_shell_obj_tip(&obj, element, e_mod, nu, t, root(), tip(), [0.0, 0.0, 1.0], "tip mean displacement z");
            let uy = run_shell_obj_tip(&obj, element, e_mod, nu, t, root(), tip(), [0.0, 1.0, 0.0], "tip mean displacement y");
            let _ = std::fs::remove_file(&obj);
            println!(
                "MH twisted shell {element} {nu_g}x{nv_g}: uz={uz:.6} ({:+.2}%), uy={uy:.6} ({:+.2}%)",
                (uz / ref_in_tip - 1.0) * 100.0,
                (uy / ref_out_tip - 1.0) * 100.0,
            );
            let tok: String = element.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
            measure(&format!("twist_shell_in_{tok}_{nu_g}x{nv_g}"), uz, ref_in_tip);
            measure(&format!("twist_shell_out_{tok}_{nu_g}x{nv_g}"), uy, ref_out_tip);
            ez.push(rel(uz, ref_in_tip));
            ey.push(rel(uy, ref_out_tip));
        }
        if ez.len() >= 2 && element != "ANCF shell 3423 (4-node)" {
            let factor = if element.starts_with("Reissner") || element.starts_with("BST") { 0.6 } else { 1.0 };
            assert!(
                ey[1] < factor * ey[0],
                "{element}: twisted out-of-plane error did not decrease by the factor {factor} ({ey:?})"
            );
        }
        let last_z = *ez.last().unwrap();
        let last_y = *ey.last().unwrap();
        assert!(last_z < tol_z, "{element}: twisted tip in-plane err {last_z:.4} >= {tol_z}");
        assert!(last_y < tol_y, "{element}: twisted tip out-of-plane err {last_y:.4} >= {tol_y}");
    }
}
