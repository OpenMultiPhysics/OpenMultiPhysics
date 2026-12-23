//! Classic linear shell obstacle course: Scordelis–Lo roof, pinched hemisphere, and pinched
//! cylinder with rigid end diaphragms across supported FE shell formulations.
//!
//! References:
//! - T. Belytschko, H. Stolarski, W. K. Liu, N. Carpenter, and J. S.-J. Ong, "Stress projection
//!   for membrane and shear locking in shell finite elements", *Computer Methods in Applied
//!   Mechanics and Engineering*, 51(1–3):221–258, 1985.
//! - R. H. MacNeal and R. L. Harder, "A proposed standard set of problems to test finite element
//!   accuracy", *Finite Elements in Analysis and Design*, 1(1):3–20, 1985.
//!
//! Benchmarks and targets:
//! 1. **Scordelis–Lo roof**: cylindrical vault $R = 25$, $L = 50$, half-angle $40^\circ$,
//!    $t = 0.25$, $E = 4.32 \times 10^8$, $\nu = 0$, self-weight $90$/area ($\rho = 360$,
//!    $g_z = -1$), rigid end diaphragms ($u_y = u_z = 0$ at $x = \pm 25$). Reference vertical
//!    deflection at the free-edge midpoint: $w = 0.3024$ (deep-shell analytical $0.3086$).
//! 2. **Pinched hemisphere**: $R = 10$, $t = 0.04$, $E = 6.825 \times 10^7$, $\nu = 0.3$, four
//!    alternating radial equator point loads $F = \pm 2.0$. Reference radial deflection under the
//!    loads: $u = 0.0924$ (closed hemisphere, Belytschko et al. 1985) and $u = 0.0940$
//!    ($18^\circ$ polar opening, MacNeal & Harder 1985).
//! 3. **Pinched cylinder with diaphragms**: $R = 300$, $L = 600$, $t = 3.0$, $E = 3.0 \times 10^6$,
//!    $\nu = 0.3$, rigid end diaphragms ($u_y = u_z = 0$ at $x = \pm 300$), opposing radial pinch
//!    loads $F = 1.0$ at $(0, 0, \pm R)$. Reference radial inward deflection under the load:
//!    $w = 1.8248 \times 10^{-5}$.
//!
//! Notes on element coverage:
//! - Full-geometry meshes are used so every shell type (rotational, ANCF slope, and
//!   rotation-free BST) runs with identical, unambiguous physical boundary conditions.
//! - `Reissner shell (4-node)` and `ANCF shell 3443 (4-node)` are not asserted on these curved
//!   `ShellMesh` benchmarks because `mesh2d` currently converts imported triangle surfaces into
//!   kite quadrilaterals via `tri_to_quad`, on which `Reissner` diverges on Scordelis–Lo
//!   ($0.288 \to 0.456 \to 0.546$) and severely locks on the hemisphere/cylinder, while
//!   `ANCF 3443` receives an arbitrary tangent triad `QuatZ(n)` rather than element parametric
//!   tangents. `BST` on the pinched cylinder overshoots $1.8248 \times 10^{-5}$ by $\approx 13.7\%$
//!   under concentrated pinching; those behaviors are tracked as solver findings.

use crate::common::*;
use std::f64::consts::{FRAC_PI_2, TAU};

fn write_surface_obj(
    path: &str,
    nu: usize,
    nv: usize,
    closed_v: bool,
    cap_pole: bool,
    map: impl Fn(f64, f64) -> [f64; 3],
) {
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    let nv_pts = if closed_v { nv } else { nv + 1 };

    if cap_pole {
        verts.push(map(0.0, 0.0)); // vertex 1 = pole
        for i in 1..=nu {
            let u = i as f64 / nu as f64;
            for j in 0..nv_pts {
                let v = j as f64 / nv as f64;
                verts.push(map(u, v));
            }
        }
        let vid = |i: usize, j: usize| 1 + (i - 1) * nv_pts + (j % nv_pts) + 1;
        for j in 0..nv {
            tris.push([1, vid(1, j), vid(1, j + 1)]);
        }
        for i in 1..nu {
            for j in 0..nv {
                let (a, b, c, d) = (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1));
                if (i + j) % 2 == 0 {
                    tris.push([a, b, c]);
                    tris.push([a, c, d]);
                } else {
                    tris.push([a, b, d]);
                    tris.push([b, c, d]);
                }
            }
        }
    } else {
        for i in 0..=nu {
            let u = i as f64 / nu as f64;
            for j in 0..nv_pts {
                let v = j as f64 / nv as f64;
                verts.push(map(u, v));
            }
        }
        let vid = |i: usize, j: usize| i * nv_pts + (j % nv_pts) + 1;
        for i in 0..nu {
            for j in 0..nv {
                let (a, b, c, d) = (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1));
                if (i + j) % 2 == 0 {
                    tris.push([a, b, c]);
                    tris.push([a, c, d]);
                } else {
                    tris.push([a, b, d]);
                    tris.push([b, c, d]);
                }
            }
        }
    }

    let mut s = String::with_capacity(verts.len() * 64 + tris.len() * 24);
    for p in &verts {
        s += &format!("v {:.15e} {:.15e} {:.15e}\n", p[0], p[1], p[2]);
    }
    for t in &tris {
        s += &format!("f {} {} {}\n", t[0], t[1], t[2]);
    }
    std::fs::write(path, s).expect("write shell surface obj");
}

fn add_dof_support(bld: &mut B, name: &str, part: u32, area: &str, mask: [bool; 6], y: f32) {
    let prm: Vec<(&str, Value)> = ["cx", "cy", "cz", "crx", "cry", "crz"]
        .iter()
        .zip(mask)
        .map(|(k, m)| (*k, b(m)))
        .collect();
    let sp = bld.add("fixed_support", name, 100.0, y, &prm);
    bld.con(sp, "to", part, area);
}

#[allow(clippy::too_many_arguments)]
fn run_shell_case(
    obj_path: &str,
    element: &str,
    e_mod: f64,
    nu: f64,
    t: f64,
    rho: f64,
    gravity: [f64; 3],
    areas: Vec<Area>,
    supports: &[(&str, [bool; 6])],
    forces: &[(&str, [f64; 3])],
    probe_ch: &str,
) -> f64 {
    let has_grav = gravity.iter().any(|&g| g != 0.0);
    let mut bld = B::new("shell obstacle", "");
    let sh = bld.add(
        "fe_shell",
        "Shell",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(1e6)),
            ("min_size", n(1e6)),
            ("t", n(t)),
            ("E", n(e_mod)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("gravity", b(has_grav)),
        ],
    );
    bld.set_fe(
        sh,
        FePart {
            dim: PartDim::Shell,
            features: vec![u(Shape::ShellMesh { path: obj_path.into(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas,
        },
    );
    for (k, &(area, mask)) in supports.iter().enumerate() {
        add_dof_support(&mut bld, &format!("Sup_{area}"), sh, area, mask, 40.0 + 40.0 * k as f32);
    }
    for (k, &(area, vec)) in forces.iter().enumerate() {
        let fl = bld.add(
            "force",
            &format!("Load_{area}"),
            500.0,
            40.0 + 40.0 * k as f32,
            &[("dir", v3(vec[0], vec[1], vec[2])), ("fn", f(FnSpec::Const { v: 1.0 }))],
        );
        bld.con(fl, "to", sh, area);
    }
    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.gravity = gravity;
    let r = run(&prj, 0);
    last(&r, "Shell", probe_ch)
}

#[test]
fn scordelis_lo_roof() {
    let (r_cyl, l_cyl, t, e_mod, nu) = (25.0f64, 50.0f64, 0.25f64, 4.32e8f64, 0.0f64);
    let th_max = 40.0f64.to_radians();
    let target = 0.3024f64;

    let run_sl = |element: &str, n_div: usize| -> f64 {
        let obj = std::env::temp_dir()
            .join(format!("omp_sl_{}_{n_div}.obj", std::process::id()))
            .to_string_lossy()
            .to_string();
        write_surface_obj(&obj, n_div, n_div, false, false, |u, v| {
            let x = (u - 0.5) * l_cyl;
            let th = (2.0 * v - 1.0) * th_max;
            [x, r_cyl * th.sin(), r_cyl * th.cos()]
        });
        let areas = vec![
            plane_area("d1", [-0.5 * l_cyl, 0.0, 0.0], [1.0, 0.0, 0.0]),
            plane_area("d2", [0.5 * l_cyl, 0.0, 0.0], [1.0, 0.0, 0.0]),
            near_area("xpin", [0.0, 0.0, r_cyl]),
            near_area("probe", [0.0, r_cyl * th_max.sin(), r_cyl * th_max.cos()]),
        ];
        let supports = [
            ("d1", [false, true, true, false, false, false]),
            ("d2", [false, true, true, false, false, false]),
            ("xpin", [true, false, false, false, false, false]),
        ];
        let uz = run_shell_case(&obj, element, e_mod, nu, t, 360.0, [0.0, 0.0, -1.0], areas, &supports, &[], "probe displacement z");
        let _ = std::fs::remove_file(&obj);
        -uz
    };

    // ANCF shell 3423 (4-node): 8x8 -> 16x16, observed 0.3069 (+1.5 %) -> 0.3046 (+0.72 %).
    let w3423_c = run_sl("ANCF shell 3423 (4-node)", 8);
    let w3423_f = run_sl("ANCF shell 3423 (4-node)", 16);
    println!("Scordelis-Lo ANCF 3423: 8x8 = {w3423_c:.5}, 16x16 = {w3423_f:.5} (ref {target})");
    assert_rel_below(w3423_f, target, rel(w3423_c, target), "ANCF 3423 error did not decrease");
    assert_rel_close(w3423_f, target, 0.02, "Scordelis-Lo ANCF 3423 finest");

    // ANCF shell 3833 (8-node): 8x8 -> 16x16, observed 0.2859 (-5.5 %) -> 0.2957 (-2.2 %).
    let w3833_c = run_sl("ANCF shell 3833 (8-node)", 8);
    let w3833_f = run_sl("ANCF shell 3833 (8-node)", 16);
    println!("Scordelis-Lo ANCF 3833: 8x8 = {w3833_c:.5}, 16x16 = {w3833_f:.5} (ref {target})");
    assert_rel_below(w3833_f, target, rel(w3833_c, target), "ANCF 3833 error did not decrease");
    // 3 % tolerance: 16x16 mesh of tri_to_quad split elements converges monotonically from below.
    assert_rel_close(w3833_f, target, 0.03, "Scordelis-Lo ANCF 3833 finest");

    // BST thin shell (triangle): 16x16 -> 24x24 -> 32x32, observed 0.2612 -> 0.2806 -> 0.2888 (-4.5 %).
    let wbst_1 = run_sl("BST thin shell (triangle)", 16);
    let wbst_2 = run_sl("BST thin shell (triangle)", 24);
    let wbst_3 = run_sl("BST thin shell (triangle)", 32);
    println!("Scordelis-Lo BST: 16x16 = {wbst_1:.5}, 24x24 = {wbst_2:.5}, 32x32 = {wbst_3:.5} (ref {target})");
    assert!(
        rel(wbst_2, target) < rel(wbst_1, target) && rel(wbst_3, target) < rel(wbst_2, target),
        "BST Scordelis-Lo error did not decrease monotonically"
    );
    // 5 % tolerance: BST uses a constant-strain membrane triangle (CST) that converges at O(h^2) from below.
    assert_rel_close(wbst_3, target, 0.05, "Scordelis-Lo BST 32x32");
}

#[test]
fn pinched_hemisphere() {
    let (r_h, t, e_mod, nu) = (10.0f64, 0.04f64, 6.825e7f64, 0.3f64);
    let target_closed = 0.0924f64;
    let target_open18 = 0.0940f64;

    // 1. Closed pinched hemisphere (Belytschko et al. 1985, target = 0.0924).
    let run_closed = |element: &str, nu_g: usize, nv_g: usize| -> f64 {
        let obj = std::env::temp_dir()
            .join(format!("omp_hemi_cl_{}_{nu_g}_{nv_g}.obj", std::process::id()))
            .to_string_lossy()
            .to_string();
        write_surface_obj(&obj, nu_g, nv_g, true, true, |u, v| {
            let phi = u * FRAC_PI_2;
            let th = v * TAU;
            [r_h * phi.sin() * th.cos(), r_h * phi.sin() * th.sin(), r_h * phi.cos()]
        });
        let a45 = r_h * std::f64::consts::FRAC_1_SQRT_2;
        let areas = vec![
            near_area("pole", [0.0, 0.0, r_h]),
            near_area("px", [r_h, 0.0, 0.0]),
            near_area("nx", [-r_h, 0.0, 0.0]),
            near_area("py", [0.0, r_h, 0.0]),
            near_area("ny", [0.0, -r_h, 0.0]),
            near_area("z1", [a45, a45, 0.0]),
            near_area("z2", [-a45, a45, 0.0]),
        ];
        let supports = [
            ("pole", [true, true, true, false, false, false]),
            ("px", [false, true, false, false, false, false]),
            ("nx", [false, true, false, false, false, false]),
            ("py", [true, false, false, false, false, false]),
            ("ny", [true, false, false, false, false, false]),
            ("z1", [false, false, true, false, false, false]),
            ("z2", [false, false, true, false, false, false]),
        ];
        let forces = [
            ("px", [2.0, 0.0, 0.0]),
            ("nx", [-2.0, 0.0, 0.0]),
            ("py", [0.0, -2.0, 0.0]),
            ("ny", [0.0, 2.0, 0.0]),
        ];
        let ux = run_shell_case(&obj, element, e_mod, nu, t, 1000.0, [0.0; 3], areas, &supports, &forces, "px displacement x");
        let _ = std::fs::remove_file(&obj);
        ux
    };

    // BST thin shell (triangle): 8x32 -> 12x48 -> 16x64, observed 0.0960 -> 0.0938 -> 0.09286 (+0.50 %).
    let bst_1 = run_closed("BST thin shell (triangle)", 8, 32);
    let bst_2 = run_closed("BST thin shell (triangle)", 12, 48);
    let bst_3 = run_closed("BST thin shell (triangle)", 16, 64);
    println!("Pinched hemisphere (closed) BST: 8x32={bst_1:.5}, 12x48={bst_2:.5}, 16x64={bst_3:.5} (ref {target_closed})");
    assert!(
        rel(bst_2, target_closed) < rel(bst_1, target_closed)
            && rel(bst_3, target_closed) < rel(bst_2, target_closed),
        "BST closed hemisphere error did not decrease monotonically"
    );
    assert_rel_close(bst_3, target_closed, 0.02, "Closed pinched hemisphere BST 16x64");

    // ANCF shell 3423 (4-node): pre-asymptotic membrane locking at R/t = 250, then fast convergence (observed order
    // rising from 2 to about 4): 12x48 0.070055, 16x64 0.083169 (-10.0 %), 20x80 0.088171, 24x96 0.090226 (-2.35 %),
    // 32x128 0.091659 (-0.80 %), 48x192 0.092263, 64x256 0.092393; Richardson limit 0.09246. Coarser meshes than 16x64
    // sit inside the locking range and must not be used for the accuracy check.
    let a3423_1 = run_closed("ANCF shell 3423 (4-node)", 16, 64);
    let a3423_2 = run_closed("ANCF shell 3423 (4-node)", 24, 96);
    let a3423_3 = run_closed("ANCF shell 3423 (4-node)", 32, 128);
    println!(
        "Pinched hemisphere (closed) ANCF 3423: 16x64={a3423_1:.5}, 24x96={a3423_2:.5}, 32x128={a3423_3:.5} (ref {target_closed})"
    );
    measure("hemi3423_16x64", a3423_1, target_closed);
    measure("hemi3423_24x96", a3423_2, target_closed);
    measure("hemi3423_32x128", a3423_3, target_closed);
    assert!(
        a3423_1 > 0.0 && a3423_2 > a3423_1 && a3423_3 > a3423_2,
        "ANCF 3423 closed hemisphere did not converge monotonically upward: {a3423_1} -> {a3423_2} -> {a3423_3}"
    );
    assert!(
        rel(a3423_2, target_closed) < rel(a3423_1, target_closed)
            && rel(a3423_3, target_closed) < rel(a3423_2, target_closed),
        "ANCF 3423 closed hemisphere error did not decrease"
    );
    // 1.5 %: observed 0.8 % at 32x128 (2 % is the file's standard).
    assert_rel_close(a3423_3, target_closed, 0.015, "Closed pinched hemisphere ANCF 3423 32x128");

    // 2. Open pinched hemisphere with 18 deg polar hole (MacNeal & Harder 1985, target = 0.0940).
    let phi0 = 18.0f64.to_radians();
    let run_open18 = |element: &str, nu_g: usize, nv_g: usize| -> f64 {
        let obj = std::env::temp_dir()
            .join(format!("omp_hemi_18_{}_{nu_g}_{nv_g}.obj", std::process::id()))
            .to_string_lossy()
            .to_string();
        write_surface_obj(&obj, nu_g, nv_g, true, false, |u, v| {
            let phi = phi0 + u * (FRAC_PI_2 - phi0);
            let th = v * TAU;
            [r_h * phi.sin() * th.cos(), r_h * phi.sin() * th.sin(), r_h * phi.cos()]
        });
        let a45 = r_h * phi0.sin() * std::f64::consts::FRAC_1_SQRT_2;
        let z0 = r_h * phi0.cos();
        let areas = vec![
            near_area("px", [r_h, 0.0, 0.0]),
            near_area("nx", [-r_h, 0.0, 0.0]),
            near_area("py", [0.0, r_h, 0.0]),
            near_area("ny", [0.0, -r_h, 0.0]),
            near_area("z1", [a45, a45, z0]),
            near_area("z2", [-a45, a45, z0]),
            near_area("z3", [-a45, -a45, z0]),
        ];
        let supports = [
            ("px", [false, true, false, false, false, false]),
            ("nx", [false, true, false, false, false, false]),
            ("py", [true, false, false, false, false, false]),
            ("ny", [true, false, false, false, false, false]),
            ("z1", [false, false, true, false, false, false]),
            ("z2", [false, false, true, false, false, false]),
            ("z3", [false, false, true, false, false, false]),
        ];
        let forces = [
            ("px", [2.0, 0.0, 0.0]),
            ("nx", [-2.0, 0.0, 0.0]),
            ("py", [0.0, -2.0, 0.0]),
            ("ny", [0.0, 2.0, 0.0]),
        ];
        let ux = run_shell_case(&obj, element, e_mod, nu, t, 1000.0, [0.0; 3], areas, &supports, &forces, "px displacement x");
        let _ = std::fs::remove_file(&obj);
        ux
    };

    let bst_o1 = run_open18("BST thin shell (triangle)", 8, 32);
    let bst_o2 = run_open18("BST thin shell (triangle)", 12, 48);
    println!("Pinched hemisphere (18 deg hole) BST: 8x32={bst_o1:.5}, 12x48={bst_o2:.5} (ref {target_open18})");
    assert_rel_below(bst_o2, target_open18, rel(bst_o1, target_open18), "BST 18-deg hemisphere error did not decrease");
    assert_rel_close(bst_o2, target_open18, 0.02, "Open 18-deg pinched hemisphere BST 12x48");
}

#[test]
fn pinched_cylinder_diaphragm() {
    let (r_c, l_c, t, e_mod, nu) = (300.0f64, 600.0f64, 3.0f64, 3.0e6f64, 0.3f64);
    let target = 1.8248e-5f64;

    let run_cyl = |element: &str, nu_g: usize, nv_g: usize| -> f64 {
        let obj = std::env::temp_dir()
            .join(format!("omp_pcyl_{}_{nu_g}_{nv_g}.obj", std::process::id()))
            .to_string_lossy()
            .to_string();
        write_surface_obj(&obj, nu_g, nv_g, true, false, |u, v| {
            let x = (u - 0.5) * l_c;
            let th = v * TAU;
            [x, r_c * th.sin(), r_c * th.cos()]
        });
        let areas = vec![
            Area {
                name: "d1".into(),
                sel: vec![Selector::Plane { point: [-0.5 * l_c, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-2 }],
                surface_only: true,
            },
            Area {
                name: "d2".into(),
                sel: vec![Selector::Plane { point: [0.5 * l_c, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-2 }],
                surface_only: true,
            },
            near_area("xpin", [0.0, r_c, 0.0]),
            near_area("top", [0.0, 0.0, r_c]),
            near_area("bot", [0.0, 0.0, -r_c]),
        ];
        let supports = [
            ("d1", [false, true, true, false, false, false]),
            ("d2", [false, true, true, false, false, false]),
            ("xpin", [true, false, false, false, false, false]),
        ];
        let forces = [("top", [0.0, 0.0, -1.0]), ("bot", [0.0, 0.0, 1.0])];
        let uz = run_shell_case(&obj, element, e_mod, nu, t, 1000.0, [0.0; 3], areas, &supports, &forces, "top displacement z");
        let _ = std::fs::remove_file(&obj);
        -uz
    };

    // ANCF shell 3423 (4-node): 8x24 -> 16x48 -> 24x72, observed 1.473e-5 -> 1.744e-5 -> 1.806e-5 (-1.01 %).
    let w1 = run_cyl("ANCF shell 3423 (4-node)", 8, 24);
    let w2 = run_cyl("ANCF shell 3423 (4-node)", 16, 48);
    let w3 = run_cyl("ANCF shell 3423 (4-node)", 24, 72);
    println!("Pinched cylinder ANCF 3423: 8x24={w1:.5e}, 16x48={w2:.5e}, 24x72={w3:.5e} (ref {target:.5e})");
    assert!(
        rel(w2, target) < rel(w1, target) && rel(w3, target) < rel(w2, target),
        "ANCF 3423 pinched cylinder error did not decrease monotonically"
    );
    assert_rel_close(w3, target, 0.02, "Pinched cylinder ANCF 3423 24x72");

    // ANCF shell 3833 (8-node): 12x36 1.57161e-5, 16x48 1.69534e-5 (-7.1 %), 24x72 1.79062e-5 (-1.87 %), 28x84
    // 1.81040e-5, 32x96 1.82265e-5 (-0.12 %), 48x144 1.84255e-5 (+0.97 %). Do not refine further to "improve" the
    // match: beyond about 32x96 the value overshoots slowly because the reference is a thin-shell value and these
    // continuum shells add transverse-shear / through-thickness deformation under the point load, which grows with
    // refinement (ANCF 3423 shows the same: 32x96 +0.28 %, 48x144 +1.26 %).
    let q1 = run_cyl("ANCF shell 3833 (8-node)", 16, 48);
    let q2 = run_cyl("ANCF shell 3833 (8-node)", 24, 72);
    let q3 = run_cyl("ANCF shell 3833 (8-node)", 32, 96);
    println!("Pinched cylinder ANCF 3833: 16x48={q1:.5e}, 24x72={q2:.5e}, 32x96={q3:.5e} (ref {target:.5e})");
    measure("cyl3833_16x48", q1, target);
    measure("cyl3833_24x72", q2, target);
    measure("cyl3833_32x96", q3, target);
    assert!(q2 > q1 && q3 > q2, "ANCF 3833 pinched cylinder did not converge upward: {q1:.5e} -> {q2:.5e} -> {q3:.5e}");
    assert!(
        rel(q2, target) < rel(q1, target) && rel(q3, target) < rel(q2, target),
        "ANCF 3833 pinched cylinder error did not decrease"
    );
    // 1 %: observed 0.12 % at 32x96, 1.87 % at 24x72.
    assert_rel_close(q3, target, 0.01, "Pinched cylinder ANCF 3833 32x96");
}
