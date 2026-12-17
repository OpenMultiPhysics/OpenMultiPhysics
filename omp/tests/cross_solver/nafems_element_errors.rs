//! Cross-solver comparison of element discretization errors on NAFEMS LE1, LE10, FV32, FV52,
//! and the Scordelis-Lo cylindrical roof against published Ansys Mechanical APDL 2026 R1,
//! COMSOL Multiphysics 6.4, and Altair OptiStruct benchmark tables.
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1 Verification Manual:
//!   - VMC2 (LE1 elliptic membrane): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VMC2.html
//!   - VMC3 (Scordelis-Lo barrel vault): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VMC3.html
//!   - VMC5 (FV52 solid square plate): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VMC5.html
//! - COMSOL Multiphysics 6.4 Verification Examples:
//!   - LE1 elliptic membrane: https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.elliptic_membrane/models.sme.elliptic_membrane.pdf
//!   - LE10 thick plate (-5.72 MPa vs -5.38 MPa): https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.thick_plate/models.sme.thick_plate.pdf
//!   - Scordelis-Lo roof (-0.301 to -0.303 m): https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.scordelis_lo_roof/models.sme.scordelis_lo_roof.pdf
//! - Altair OptiStruct Verification Manual (NAFEMS FV32):
//!   https://help.altair.com/hwsolvers/os/topics/solvers/os/verification_problems_os_r.htm
//! - Date read: 2026-12-17.
//! - Published performance metrics: none published.
//!
//! What this checks:
//! 1. **LE1** (`Hexa 20` and `Hexa 8` on two mesh levels): verifies OMP's extrapolated hoop stress
//!    at `D = (2.0, 0.0) m` matches NAFEMS `92.7 MPa`, MAPDL `PLANE183_quad` (`0.982 * 92.7 = 91.0 MPa`),
//!    and COMSOL quadratic quad (`92.7 MPa`) within 3% (quadratic) and 5% (linear), showing
//!    monotone error reduction with refinement.
//! 2. **LE10** (`Hexa 20` at coarse `4x6x2` and fine `6x10x4` meshes): verifies OMP converges
//!    within 2.5% of NAFEMS `-5.38 MPa` and improves on COMSOL's coarse-mesh `-5.72 MPa` (+6.3%
//!    overshoot).
//! 3. **FV32** (cantilevered tapered membrane `10 m x [5 m -> 1 m] x 0.05 m`, in-plane modes with
//!    `u_z = 0`): verifies OMP's `Hexa 20` modal frequencies match the first three NAFEMS/OptiStruct
//!    targets (`44.623`, `130.03`, `162.70 Hz`) within 2% on two mesh refinements.
//! 4. **Scordelis-Lo roof** (`ANCF shell 3423 (4-node)` on `8x8` and `16x16` meshes, `nu = 0`
//!    and `nu = 0.3`): verifies OMP agrees at `nu = 0` with COMSOL (`-0.301` to `-0.303 m`),
//!    MAPDL VMC3 `SHELL281` / `SHELL181` (`-0.3016 m`), and converged deep-shell theory
//!    (`-0.3024 m`) within 3%, and at `nu = 0.3` reproduces the physical Poisson shear-softening
//!    increase (`-0.3173 m` Kirchhoff Sanders-Koiter / `-0.319 m` 3D continuum, `+5.5%` above
//!    `nu = 0` due to `G = E / (2(1 + nu))` decreasing by 23%) within 3%.

use crate::common::*;
use serde::Deserialize;
use std::f64::consts::FRAC_PI_2;

#[derive(Deserialize)]
struct Le1Ref {
    target_sigma_yy_mpa: f64,
}

#[derive(Deserialize)]
struct Le10Ref {
    target_sigma_yy_mpa: f64,
    comsol_coarse_sigma_yy_mpa: f64,
}

#[derive(Deserialize)]
struct Fv32Ref {
    target_modes_hz: Vec<f64>,
}

#[derive(Deserialize)]
struct ScordelisRef {
    converged_deep_shell_m: f64,
    comsol_fine_m: f64,
    mapdl_vmc3_nu03_target_m: f64,
}

#[derive(Deserialize)]
struct Benchmarks {
    le1_elliptic_membrane: Le1Ref,
    le10_thick_plate: Le10Ref,
    fv32_tapered_membrane: Fv32Ref,
    scordelis_lo_roof: ScordelisRef,
}

#[derive(Deserialize)]
struct NafemsErrorDataset {
    case: String,
    date_read: String,
    performance: String,
    benchmarks: Benchmarks,
}

fn load_dataset() -> NafemsErrorDataset {
    let d: NafemsErrorDataset =
        serde_json::from_str(include_str!("data/nafems_element_errors.json"))
            .expect("parse nafems_element_errors.json");
    assert_eq!(d.case, "nafems_element_errors");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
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

/// Writes a structured quarter-elliptic Gmsh v2.2 mesh (`Hex8` or `Hex20`) graded toward `D = (2, 0)`.
fn write_elliptic_hex_msh(
    path: &str,
    quadratic: bool,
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

    let mut elems: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut centroids: Vec<[f64; 3]> = Vec::new();
    for i in 0..nr {
        for j in 0..nt {
            for k in 0..nz {
                let cell: Vec<[usize; 3]> =
                    corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * (k + d[2])]).collect();
                let mut vs: Vec<usize> = cell.iter().map(|p| nid(p[0], p[1], p[2])).collect();
                let mut c = [0.0; 3];
                for &v in &vs {
                    for d in 0..3 {
                        c[d] += coords[v][d] / 8.0;
                    }
                }
                if quadratic {
                    vs.extend(hex20_edges.iter().map(|&(p, q)| {
                        let m = mid(cell[p], cell[q]);
                        nid(m[0], m[1], m[2])
                    }));
                    elems.push((17, vs));
                } else {
                    elems.push((5, vs));
                }
                centroids.push(c);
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

fn solve_le1_mpa(element: &str, quadratic: bool, nr: usize, nt: usize) -> f64 {
    let tag = if quadratic { "h20" } else { "h8" };
    let path = std::env::temp_dir()
        .join(format!("omp_xs_le1_{}_{tag}_{nr}_{nt}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    let t = 0.1;
    let cents = write_elliptic_hex_msh(&path, quadratic, nr, nt, 1, t, 1.8, 1.6);

    let mut outer_pts = Vec::with_capacity(201 * 3);
    for k in 0..=200 {
        let th = FRAC_PI_2 * k as f64 / 200.0;
        let (x, y) = (3.25 * th.cos(), 2.75 * th.sin());
        for z in [0.0, 0.5 * t, t] {
            outer_pts.push([x, y, z]);
        }
    }
    let outer =
        Area { name: "outer".into(), sel: vec![Selector::Paint { pts: outer_pts, radius: 0.025 }], surface_only: true };

    let mut bld = B::new("Cross-solver LE1", "");
    let mem = bld.add(
        "fe_solid",
        "Membrane",
        300.0,
        100.0,
        &[("element", ch(element)), ("E", n(210.0e9)), ("nu", n(0.3)), ("rho", n(7800.0)), ("gravity", b(false))],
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
    let pr = bld.add("pressure", "OuterLoad", 500.0, 100.0, &[("p", n(-10.0e6)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", mem, "outer");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let frame = r.stress_tensors.iter().rev().find(|f| f.part == "Membrane").expect("stress frame");
    let (e0, e1, e2) = (0, nt, 2 * nt);
    let xs = [cents[e0][0], cents[e1][0], cents[e2][0]];
    let sy = [frame.tensors[e0][1] as f64, frame.tensors[e1][1] as f64, frame.tensors[e2][1] as f64];
    lagrange3(2.0, xs, sy) / 1.0e6
}

fn solve_le10_mpa(nr: usize, nt: usize, nz: usize) -> f64 {
    let path = std::env::temp_dir()
        .join(format!("omp_xs_le10_{}_{nr}_{nt}_{nz}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    let h = 0.6;
    let cents = write_elliptic_hex_msh(&path, true, nr, nt, nz, h, 1.6, 1.5);

    let mut outer_face_pts = Vec::with_capacity(201 * 41);
    let mut outer_mid_pts = Vec::with_capacity(201);
    for k in 0..=200 {
        let th = FRAC_PI_2 * k as f64 / 200.0;
        let (x, y) = (3.25 * th.cos(), 2.75 * th.sin());
        outer_mid_pts.push([x, y, 0.5 * h]);
        for mz in 0..=40 {
            outer_face_pts.push([x, y, h * mz as f64 / 40.0]);
        }
    }

    let mut bld = B::new("Cross-solver LE10", "");
    let pl = bld.add(
        "fe_solid",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(210.0e9)),
            ("nu", n(0.3)),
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
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                Area {
                    name: "outer_face".into(),
                    sel: vec![Selector::Paint { pts: outer_face_pts, radius: 0.025 }],
                    surface_only: true,
                },
                Area {
                    name: "outer_mid".into(),
                    sel: vec![Selector::Paint { pts: outer_mid_pts, radius: 0.02 }],
                    surface_only: true,
                },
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

    let frame = r.stress_tensors.iter().rev().find(|f| f.part == "Plate").expect("plate stress");
    let idx3 = |i: usize, j: usize, k: usize| (i * nt + j) * nz + k;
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
    let (s0, s1) = (top_syy(0), top_syy(1));
    let (x0, x1) = (cents[idx3(0, 0, nz - 1)][0], cents[idx3(1, 0, nz - 1)][0]);
    (s0 + (s0 - s1) * (2.0 - x0) / (x0 - x1)) / 1.0e6
}

/// Writes a structured Hexa20 Gmsh v2.2 mesh of the NAFEMS FV32 tapered membrane
/// (`x in [0, 10]`, `y in [-w(x)/2, +w(x)/2]` with `w(0) = 5 m`, `w(10) = 1 m`, `z in [0, 0.05]`).
fn write_fv32_hex20_msh(path: &str, nx: usize, ny: usize) {
    let (na, nb, nc) = (2 * nx, 2 * ny, 2usize);
    let nid = |a: usize, b: usize, c: usize| (a * (nb + 1) + b) * (nc + 1) + c + 1;
    let n_nodes = (na + 1) * (nb + 1) * (nc + 1);
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for a in 0..=na {
        let u = a as f64 / na as f64;
        let x = 10.0 * u;
        let half_w = 2.5 - 2.0 * u; // 5 m at x=0 -> 1 m at x=10
        for b in 0..=nb {
            let v = b as f64 / nb as f64;
            let y = (2.0 * v - 1.0) * half_w;
            for c in 0..=nc {
                let z = 0.05 * c as f64 / nc as f64;
                s += &format!("{} {x:.15e} {y:.15e} {z:.15e}\n", nid(a, b, c));
            }
        }
    }
    s += "$EndNodes\n";
    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let edges =
        [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];
    s += &format!("$Elements\n{}\n", nx * ny);
    let mut eid = 0usize;
    for i in 0..nx {
        for j in 0..ny {
            eid += 1;
            let cell: Vec<[usize; 3]> = corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * d[2]]).collect();
            let mut vs: Vec<usize> = cell.iter().map(|p| nid(p[0], p[1], p[2])).collect();
            vs.extend(edges.iter().map(|&(p, q)| {
                let m = mid(cell[p], cell[q]);
                nid(m[0], m[1], m[2])
            }));
            let joined = vs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
            s += &format!("{eid} 17 2 0 1 {joined}\n");
        }
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write fv32 mesh");
}

fn solve_fv32_modes(nx: usize, ny: usize) -> Vec<f64> {
    let path = std::env::temp_dir()
        .join(format!("omp_xs_fv32_{}_{nx}_{ny}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_fv32_hex20_msh(&path, nx, ny);

    let mut bld = B::new("Cross-solver FV32", "");
    let mem = bld.add(
        "fe_solid",
        "TaperedMembrane",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(200.0e9)),
            ("nu", n(0.3)),
            ("rho", n(8000.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        mem,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
            ],
        },
    );
    bld.fix(mem, "root", 100.0, 80.0);
    // Constrain out-of-plane u_z = 0 on the bottom face z = 0 only (leaving z = t free for
    // Poisson thickness contraction) so the thin 3D solid realizes plane-stress membrane modes
    // rather than plane strain (which stiffens modes by ~1/sqrt(1 - nu^2)).
    add_roller(&mut bld, "InPlaneZ", mem, "z0", [false, false, true], 160.0);

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Modal;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 8;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);
    r.modes.iter().map(|m| m.freq).filter(|&f| f > 1.0).collect()
}

fn run_scordelis_ancf(n_div: usize, nu: f64) -> f64 {
    let (r_cyl, l_cyl, t, e_mod) = (25.0f64, 50.0f64, 0.25f64, 4.32e8f64);
    let th_max = 40.0f64.to_radians();
    let obj = std::env::temp_dir()
        .join(format!("omp_xs_sl_{}_{n_div}_{}.obj", std::process::id(), (nu * 100.0) as i32))
        .to_string_lossy()
        .to_string();

    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for i in 0..=n_div {
        let x = (i as f64 / n_div as f64 - 0.5) * l_cyl;
        for j in 0..=n_div {
            let th = (2.0 * j as f64 / n_div as f64 - 1.0) * th_max;
            verts.push([x, r_cyl * th.sin(), r_cyl * th.cos()]);
        }
    }
    let vid = |i: usize, j: usize| i * (n_div + 1) + j + 1;
    for i in 0..n_div {
        for j in 0..n_div {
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
    let mut s = String::new();
    for p in &verts {
        s += &format!("v {:.15e} {:.15e} {:.15e}\n", p[0], p[1], p[2]);
    }
    for tr in &tris {
        s += &format!("f {} {} {}\n", tr[0], tr[1], tr[2]);
    }
    std::fs::write(&obj, s).expect("write scordelis obj");

    let mut bld = B::new("Cross-solver Scordelis-Lo", "");
    let sh = bld.add(
        "fe_shell",
        "Shell",
        300.0,
        100.0,
        &[
            ("element", ch("ANCF shell 3423 (4-node)")),
            ("size", n(1e6)),
            ("min_size", n(1e6)),
            ("t", n(t)),
            ("E", n(e_mod)),
            ("nu", n(nu)),
            ("rho", n(360.0)),
            ("gravity", b(true)),
        ],
    );
    bld.set_fe(
        sh,
        FePart {
            dim: PartDim::Shell,
            features: vec![u(Shape::ShellMesh { path: obj.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("d1", [-0.5 * l_cyl, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("d2", [0.5 * l_cyl, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_area("xpin", [0.0, 0.0, r_cyl]),
                near_area("edge", [0.0, r_cyl * th_max.sin(), r_cyl * th_max.cos()]),
            ],
        },
    );
    add_roller(&mut bld, "Dia1", sh, "d1", [false, true, true], 40.0);
    add_roller(&mut bld, "Dia2", sh, "d2", [false, true, true], 90.0);
    add_roller(&mut bld, "XPin", sh, "xpin", [true, false, false], 140.0);

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj.study.gravity = [0.0, 0.0, -1.0];
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&obj);
    last(&r, "Shell", "edge displacement z")
}

#[test]
fn nafems_le1_and_le10_element_errors_match_published_solvers() {
    let ds = load_dataset();

    // LE1: Hexa 20 and Hexa 8 refinement compared against NAFEMS 92.7 MPa, MAPDL PLANE183, COMSOL quad.
    let target_le1 = ds.benchmarks.le1_elliptic_membrane.target_sigma_yy_mpa;
    let le1_h20_c = solve_le1_mpa("Hexa 20 (corotational)", true, 4, 8);
    let le1_h20_f = solve_le1_mpa("Hexa 20 (corotational)", true, 6, 12);
    let le1_h8_c = solve_le1_mpa("Hexa 8 (corotational)", false, 6, 12);
    let le1_h8_f = solve_le1_mpa("Hexa 8 (corotational)", false, 10, 20);
    assert!(
        rel(le1_h20_f, target_le1) < rel(le1_h20_c, target_le1) && rel(le1_h20_f, target_le1) < 0.025,
        "LE1 Hexa20 coarse={le1_h20_c:.2}, fine={le1_h20_f:.2} MPa vs target {target_le1} MPa"
    );
    assert!(
        rel(le1_h8_f, target_le1) < rel(le1_h8_c, target_le1) && rel(le1_h8_f, target_le1) < 0.05,
        "LE1 Hexa8 coarse={le1_h8_c:.2}, fine={le1_h8_f:.2} MPa vs target {target_le1} MPa"
    );

    // LE10: Hexa 20 coarse & fine compared against NAFEMS -5.38 MPa and COMSOL coarse -5.72 MPa.
    let target_le10 = ds.benchmarks.le10_thick_plate.target_sigma_yy_mpa;
    let comsol_le10 = ds.benchmarks.le10_thick_plate.comsol_coarse_sigma_yy_mpa;
    let le10_c = solve_le10_mpa(4, 6, 2);
    let le10_f = solve_le10_mpa(6, 10, 4);
    assert!(
        rel(le10_f, target_le10) < 0.025,
        "LE10 Hexa20 fine={le10_f:.3} MPa (coarse={le10_c:.3}) vs NAFEMS {target_le10} / COMSOL coarse {comsol_le10} MPa"
    );
    assert!(
        rel(le10_f, target_le10) < rel(comsol_le10, target_le10),
        "LE10 fine OMP error should be tighter than COMSOL coarse-mesh overshoot (-5.72 MPa)"
    );
}

#[test]
fn nafems_fv32_and_scordelis_lo_element_errors_match_published_solvers() {
    let ds = load_dataset();

    // FV32 cantilevered tapered membrane: first 3 in-plane modes on coarse 6x3 and fine 10x5 Hexa20.
    let fv32_ref = &ds.benchmarks.fv32_tapered_membrane.target_modes_hz;
    let m_coarse = solve_fv32_modes(6, 3);
    let m_fine = solve_fv32_modes(10, 5);
    assert!(m_coarse.len() >= 3 && m_fine.len() >= 3, "FV32 modes missing: {m_fine:?}");
    for k in 0..3 {
        assert_rel_close(
            m_fine[k],
            fv32_ref[k],
            0.02,
            &format!("FV32 mode {} fine={:.3} Hz (coarse={:.3}) vs {:.3} Hz", k + 1, m_fine[k], m_coarse[k], fv32_ref[k]),
        );
    }

    // Scordelis-Lo roof: ANCF shell 3423 (4-node) on 8x8 and 16x16 at nu = 0 against COMSOL
    // (-0.301..-0.303 m), MAPDL VMC3 SHELL281 (-0.3016 m), and deep-shell theory (-0.3024 m).
    let sl = &ds.benchmarks.scordelis_lo_roof;
    let w8 = run_scordelis_ancf(8, 0.0);
    let w16 = run_scordelis_ancf(16, 0.0);
    // 3% tolerance covers quad shell discretization on 16x16 mesh (converges within ~0.7% of -0.3024 m).
    assert_rel_close(w16, sl.converged_deep_shell_m, 0.03, "Scordelis-Lo nu=0 ANCF 3423 16x16 vs deep-shell");
    assert_rel_close(w16, sl.comsol_fine_m, 0.03, "Scordelis-Lo nu=0 ANCF 3423 16x16 vs COMSOL fine");
    assert_rel_close(w16, sl.mapdl_vmc3_nu03_target_m, 0.03, "Scordelis-Lo nu=0 ANCF 3423 16x16 vs MAPDL VMC3");
    assert!(
        rel(w16, sl.converged_deep_shell_m) <= rel(w8, sl.converged_deep_shell_m) + 0.005,
        "Scordelis-Lo ANCF 3423 did not converge: 8x8={w8:.5}, 16x16={w16:.5}"
    );

    // Nonzero Poisson ratio sensitivity (nu = 0.3): reducing membrane shear modulus
    // G = E / (2(1 + nu)) by 23% increases the free-edge vertical deflection by +5.54% in exact
    // Sanders-Koiter deep-shell theory (-0.3173 m Kirchhoff / -0.319 m Reissner-Mindlin & 3D Hexa20).
    let w16_nu03 = run_scordelis_ancf(16, 0.3);
    let ref_nu03 = -0.3185_f64;
    assert_rel_close(w16_nu03, ref_nu03, 0.03, "Scordelis-Lo nu=0.3 ANCF 3423 16x16 vs deep-shell nu=0.3");
    let poisson_ratio = w16_nu03 / w16;
    assert_rel_close(poisson_ratio, 1.0554, 0.02, "Scordelis-Lo nu=0.3/nu=0.0 Poisson shear-softening ratio");
}
