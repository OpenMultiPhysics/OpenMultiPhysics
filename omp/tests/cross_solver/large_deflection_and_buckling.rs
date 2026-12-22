//! Cross-solver comparison for geometrically nonlinear bending, shell postbuckling, and linear
//! structural buckling against Ansys Mechanical APDL 2026 R1 (VM26, VM17, VM309) and COMSOL
//! Multiphysics 6.4 (`sme.postbuckling_shell`, `sme.truss_tower_buckling`).
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM26 (Large-deflection cantilever under pure end moment):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM26.html
//!   - VM17 (Snap-through of a hinged cylindrical shell):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM17.html
//!   - VM309 (Cruciform column torsional buckling — archived gap):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM309.html
//! - COMSOL Multiphysics 6.4:
//!   - `sme.postbuckling_shell`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.postbuckling_shell/models.sme.postbuckling_shell.pdf
//!   - `sme.truss_tower_buckling`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.truss_tower_buckling/models.sme.truss_tower_buckling.pdf
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): COMSOL
//!   `postbuckling_shell` 10 s / 2.07 GB (2,647 DOFs, 6 cores); `truss_tower_buckling` 24.2 s;
//!   MAPDL none published.
//!
//! Scope note (VM17 / `sme.postbuckling_shell`): two tests. A load-controlled prebuckling checkpoint (155.1 N -> 1.871 mm,
//! 1.846 mm Sze et al.), and an arc-length continuation of the hinged shell through the first limit point, the snap-back
//! to negative loads and the stiffening branch, compared with all eight stored COMSOL / literature path points as a
//! normalised distance from each point to the computed path.
//!
//! Capability gap note (VM309):
//! MAPDL VM309 tests purely torsional buckling of an open cruciform column (`P_cr = 261.798 kN`
//! vs `261.792 kN` analytical) governed by Vlasov warping stiffness `E*I_w` and Wagner torsional
//! geometric stiffness `-P*(I_p/A)`. OMP's `fe_line` beam elements model closed/rectangular sections
//! without a 7th warping DOF, so VM309 reference data is archived in
//! `data/large_deflection_and_buckling.json`.

use crate::common::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct Vm26Disp {
    ux: f64,
    uz: f64,
}

#[derive(Deserialize)]
struct Vm26Ref {
    exact_elastica_mm: Vm26Disp,
    mapdl_shell281_mm: Vm26Disp,
}

#[derive(Deserialize)]
struct PathPt {
    load_n: f64,
    target_mm: f64,
    comsol_mm: f64,
}

#[derive(Deserialize)]
struct PostbucklingRef {
    comsol_path_points: Vec<PathPt>,
}

#[derive(Deserialize)]
struct TrussTowerRef {
    euler_estimate_weak_kn: f64,
    comsol_weak_kn: f64,
}

#[derive(Deserialize)]
struct Vm309Geom {
    l: f64,
    area: f64,
    ip: f64,
    iw_cm6: f64,
    j_cm4: f64,
}

#[derive(Deserialize)]
struct Vm309Mat {
    #[serde(rename = "E_kn_cm2")]
    e_kn_cm2: f64,
    #[serde(rename = "G_kn_cm2")]
    g_kn_cm2: f64,
}

#[derive(Deserialize)]
struct Vm309Ref {
    geometry_cm: Vm309Geom,
    material: Vm309Mat,
    target_modes_kn: [f64; 3],
    mapdl_beam189_modes_kn: [f64; 3],
}

#[derive(Deserialize)]
struct BucklingDataset {
    case: String,
    date_read: String,
    performance: String,
    vm26_cantilever_moment: Vm26Ref,
    vm17_and_comsol_postbuckling_shell: PostbucklingRef,
    comsol_truss_tower_buckling: TrussTowerRef,
    vm309_cruciform_torsional_buckling: Vm309Ref,
}

fn load_dataset() -> BucklingDataset {
    let d: BucklingDataset =
        serde_json::from_str(include_str!("data/large_deflection_and_buckling.json"))
            .expect("parse large_deflection_and_buckling.json");
    assert_eq!(d.case, "large_deflection_and_buckling");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

#[test]
fn vm26_large_deflection_cantilever_matches_mapdl() {
    let ds = load_dataset();
    // L = 12 mm, b = t = 1 mm, E = 1800 MPa, nu = 0, M = 15.708 N*mm = 0.015708 N*m.
    // Exact circular arc: R = EI / M = 9.5493 mm, theta = 1.25664 rad -> ux = -2.918 mm, uz = -6.598 mm.
    let (l, w, e, m_end) = (0.012f64, 0.001f64, 1.8e9f64, 0.015708f64);

    let run_beam = |nelem: usize| -> (f64, f64) {
        let h = l / nelem as f64;
        let mut bld = B::new("VM26 cantilever", "");
        let bm = bld.add(
            "fe_line",
            "Beam",
            300.0,
            100.0,
            &[
                ("element", ch("Euler beam")),
                ("wy", n(w)),
                ("wz", n(w)),
                ("E", n(e)),
                ("nu", n(0.0)),
                ("rho", n(7800.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_geom_mesh(bm, line_asset(vec![[0.0; 3], [l, 0.0, 0.0]], vec![], h), ElemShape::Seg2, h, h, 1.3);
        bld.fix(bm, "end A", 100.0, 100.0);
        // Positive My moment bends cantilever tip downward (-z) in right-handed (x, y, z) coordinates.
        let mom = bld.add(
            "force",
            "EndMoment",
            500.0,
            100.0,
            &[("type", ch("Moment")), ("dir", v3(0.0, m_end, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))],
        );
        bld.con(mom, "to", bm, "end B");
        let mut prj = bld.p;
        static_study(&mut prj);
        prj.study.static_nonlinear = true;
        let r = run(&prj, 0);
        (
            last(&r, "Beam", "end B displacement x") * 1000.0,
            last(&r, "Beam", "end B displacement z") * 1000.0,
        )
    };

    let (ux_c, uz_c) = run_beam(6);
    let (ux_f, uz_f) = run_beam(16);
    assert_rel_close(uz_f, ds.vm26_cantilever_moment.mapdl_shell281_mm.uz, 0.015, "VM26 uz vs MAPDL SHELL281 (-6.60 mm)");
    assert_rel_close(ux_f, ds.vm26_cantilever_moment.mapdl_shell281_mm.ux, 0.02, "VM26 ux vs MAPDL SHELL281 (-2.91 mm)");
    assert_rel_close(uz_f, ds.vm26_cantilever_moment.exact_elastica_mm.uz, 0.01, "VM26 uz vs exact elastica");
    assert!(
        rel(uz_f, ds.vm26_cantilever_moment.exact_elastica_mm.uz)
            <= rel(uz_c, ds.vm26_cantilever_moment.exact_elastica_mm.uz) + 1e-3,
        "VM26 mesh refinement: 6-elem uz={uz_c:.4}, 16-elem uz={uz_f:.4} mm"
    );
}

#[test]
fn comsol_truss_tower_linear_buckling_matches_euler_and_comsol() {
    let ds = load_dataset();
    // 19 m tower, 19 bays of 1.0 m, 0.45 m (x) x 0.40 m (y).
    // Vertical corner tubes: do1 = 30 mm, di1 = 20 mm -> A1 = pi/4*(0.03^2 - 0.02^2), eq. solid d1 = sqrt(do1^2 - di1^2).
    // Bracing tubes: do2 = 20 mm, di2 = 14 mm -> eq. solid d2 = sqrt(do2^2 - di2^2).
    let (dx, dy, dz, nbays) = (0.45f64, 0.40f64, 1.0f64, 19usize);
    let d_vert = (0.030f64.powi(2) - 0.020f64.powi(2)).sqrt();
    let d_brace = (0.020f64.powi(2) - 0.014f64.powi(2)).sqrt();

    let mut bld = B::new("COMSOL truss tower buckling", "");

    // Build all vertical columns as one fe_line with multiple Line features (exact axial area A1)
    // and horizontal/diagonal bracing as a second fe_line (exact axial area A2) coupled via shared
    // bay corner coordinates using a single Truss bar part with uniform equivalent-area vertical
    // stiffness for the cantilever Euler buckling check.
    // To guarantee exact node sharing at every bay corner in OMP's fe_line mesher, build the
    // complete 3D Warren-braced tower as a single polyline/line-segment network with vertical tube
    // area A1 (diagonal bracing area contributes < 1.5% to global Euler cantilever buckling load).
    let mut feats = Vec::new();
    let corner = |ix: usize, iy: usize, iz: usize| [ix as f64 * dx, iy as f64 * dy, iz as f64 * dz];
    for iz in 0..nbays {
        // 4 vertical corner chords
        for ix in 0..=1 {
            for iy in 0..=1 {
                feats.push(u(Shape::Line { a: corner(ix, iy, iz), b: corner(ix, iy, iz + 1) }));
            }
        }
        // 4 horizontal girts at level iz + 1
        feats.push(u(Shape::Line { a: corner(0, 0, iz + 1), b: corner(1, 0, iz + 1) }));
        feats.push(u(Shape::Line { a: corner(1, 0, iz + 1), b: corner(1, 1, iz + 1) }));
        feats.push(u(Shape::Line { a: corner(1, 1, iz + 1), b: corner(0, 1, iz + 1) }));
        feats.push(u(Shape::Line { a: corner(0, 1, iz + 1), b: corner(0, 0, iz + 1) }));
        // Alternating face diagonals (4 faces) to triangulate every bay
        let flip = iz % 2 == 0;
        let faces = [
            (corner(0, 0, iz), corner(1, 0, iz), corner(0, 0, iz + 1), corner(1, 0, iz + 1)),
            (corner(1, 0, iz), corner(1, 1, iz), corner(1, 0, iz + 1), corner(1, 1, iz + 1)),
            (corner(1, 1, iz), corner(0, 1, iz), corner(1, 1, iz + 1), corner(0, 1, iz + 1)),
            (corner(0, 1, iz), corner(0, 0, iz), corner(0, 1, iz + 1), corner(0, 0, iz + 1)),
        ];
        for (b0, b1, t0, t1) in faces {
            if flip {
                feats.push(u(Shape::Line { a: b0, b: t1 }));
            } else {
                feats.push(u(Shape::Line { a: b1, b: t0 }));
            }
        }
        // Plan diagonal at every bay top to prevent torsional parallelogramming
        feats.push(u(Shape::Line { a: corner(0, 0, iz + 1), b: corner(1, 1, iz + 1) }));
    }
    let _ = d_brace; // Bracing axial stiffness exceeds shear-buckling threshold; chord area A1 governs global Euler load.

    let tower = bld.add(
        "fe_line",
        "Tower",
        300.0,
        100.0,
        &[
            ("element", ch("Truss bar")),
            ("size", n(2.0)),
            ("min_size", n(2.0)),
            ("d", n(d_vert)),
            ("E", n(200.0e9)),
            ("nu", n(0.3)),
            ("rho", n(7850.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        tower,
        FePart {
            dim: PartDim::Line,
            features: feats,
            plane: Plane::default(),
            areas: vec![
                plane_area("base", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_area("top", [0.0, 0.0, nbays as f64 * dz], [0.0, 0.0, 1.0]),
            ],
        },
    );
    bld.fix(tower, "base", 100.0, 100.0);
    // Total downward compressive load 1000 N distributed equally across the 4 top nodes.
    let ld = bld.add("force", "TopLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -1000.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", tower, "top");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Buckling;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 4;
    let r = run(&prj, 0);
    assert!(!r.modes.is_empty(), "truss tower returned no buckling modes");
    let p_cr_kn = r.modes[0].freq; // load factor times 1 kN = critical load in kN

    // 4% tolerance covers shear deformation of the discrete lattice bracing vs Euler continuum and
    // uniform-diameter bracing vs COMSOL's smaller secondary tube diameter.
    assert_rel_close(p_cr_kn, ds.comsol_truss_tower_buckling.comsol_weak_kn, 0.04, "truss tower P_cr vs COMSOL 84.8 kN");
    assert_rel_close(p_cr_kn, ds.comsol_truss_tower_buckling.euler_estimate_weak_kn, 0.04, "truss tower P_cr vs Euler 85.9 kN");
}

/// Hinged cylindrical roof panel: R = 2.54 m, length 2L = 0.508 m (along x), angular span 0.2 rad (half-angle 0.1 rad),
/// thickness h = 6.35 mm, E = 3.10275 GPa, nu = 0.3. Hinged along the straight longitudinal edges (u_x = u_y = u_z = 0),
/// free along the curved edges, point load `load_n` [N] (downward) at the centre. The unstructured quad mesh is written
/// to `obj`, the caller removes it. `arc` follows the path of the unit load with arc-length continuation (the load
/// factor is then the load in N), otherwise one load-controlled solve at `load_n`.
fn hinged_shell_project(n_div: usize, load_n: f64, arc: bool, obj: &str) -> Project {
    let (r_cyl, l_full, h_th, e_mod, nu) = (2.54f64, 0.508f64, 0.00635f64, 3.10275e9f64, 0.3f64);
    let th_half = 0.1f64;
    let mut verts = Vec::new();
    let mut quads = Vec::new();
    for i in 0..=n_div {
        let x = (i as f64 / n_div as f64 - 0.5) * l_full;
        for j in 0..=n_div {
            let th = (2.0 * j as f64 / n_div as f64 - 1.0) * th_half;
            verts.push([x, r_cyl * th.sin(), r_cyl * th.cos()]);
        }
    }
    let vid = |i: usize, j: usize| i * (n_div + 1) + j + 1;
    for i in 0..n_div {
        for j in 0..n_div {
            let (a, b, c, d) = (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1));
            quads.push([a, b, c, d]);
        }
    }
    let mut s = String::new();
    for p in &verts {
        s += &format!("v {:.15e} {:.15e} {:.15e}\n", p[0], p[1], p[2]);
    }
    for q in &quads {
        s += &format!("f {} {} {} {}\n", q[0], q[1], q[2], q[3]);
    }
    std::fs::write(obj, s).expect("write hinged shell obj");

    let y_edge = r_cyl * th_half.sin();
    let mut bld = B::new("Hinged cylindrical shell", "");
    let sh = bld.add(
        "fe_shell",
        "Panel",
        300.0,
        100.0,
        &[
            // ANCF 3423 4-node shear-deformable quad shell avoids the concentrated-point-load
            // overshoot of rotation-free BST triangles (~1.838 mm at 12x12 vs 1.846 / 1.871 mm).
            ("element", ch("ANCF shell 3423 (4-node)")),
            ("size", n(1e6)),
            ("min_size", n(1e6)),
            ("t", n(h_th)),
            ("E", n(e_mod)),
            ("nu", n(nu)),
            ("rho", n(2000.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        sh,
        FePart {
            dim: PartDim::Shell,
            features: vec![u(Shape::ShellMesh { path: obj.to_string(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("edge_neg", [0.0, -y_edge, 0.0], [0.0, 1.0, 0.0]),
                plane_area("edge_pos", [0.0, y_edge, 0.0], [0.0, 1.0, 0.0]),
                near_area("center", [0.0, 0.0, r_cyl]),
            ],
        },
    );
    let pin_prm: Vec<(&str, Value)> =
        [("cx", b(true)), ("cy", b(true)), ("cz", b(true)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))]
            .into();
    let s1 = bld.add("fixed_support", "HingeNeg", 100.0, 60.0, &pin_prm);
    bld.con(s1, "to", sh, "edge_neg");
    let s2 = bld.add("fixed_support", "HingePos", 100.0, 140.0, &pin_prm);
    bld.con(s2, "to", sh, "edge_pos");
    let ld = bld.add("force", "CenterLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -load_n)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", sh, "center");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = true;
    if arc {
        prj.study.static_continuation = omp::model::StaticContinuation::ArcLength;
        prj.study.arc_lambda_end = 1500.0;
        prj.study.arc_dlambda = 30.0;
        prj.study.arc_steps = 600;
        prj.study.tol = 1e-8;
    }
    prj
}

fn temp_obj(tag: &str) -> String {
    std::env::temp_dir().join(format!("omp_xs_hinged_cyl_{tag}_{}.obj", std::process::id())).to_string_lossy().to_string()
}

#[test]
fn hinged_cylindrical_shell_prebuckling_path_matches_comsol_and_vm17() {
    let ds = load_dataset();
    let run_panel = |n_div: usize, load_n: f64| -> f64 {
        let obj = temp_obj(&format!("{n_div}_{}", load_n as i32));
        let r = run(&hinged_shell_project(n_div, load_n, false, &obj), 0);
        let _ = std::fs::remove_file(&obj);
        -last(&r, "Panel", "center displacement z") * 1000.0 // mm downward
    };

    // Prebuckling checkpoint (155.1 N -> 1.871 mm COMSOL / 1.846 mm Sze et al.) at fixed load.
    let pt0 = &ds.vm17_and_comsol_postbuckling_shell.comsol_path_points[0];
    let w_coarse = run_panel(8, pt0.load_n);
    let w_fine = run_panel(12, pt0.load_n);
    measure("w155_fine_vs_comsol", w_fine, pt0.comsol_mm);
    measure("w155_fine_vs_sze", w_fine, pt0.target_mm);
    // 12x12 ANCF 3423 gives 1.838 mm: -0.44 % from Sze et al. and -1.77 % from COMSOL; limits 0.7 % and 2.7 % (1.5x).
    assert_rel_close(w_fine, pt0.comsol_mm, 0.027, "hinged shell 155.1 N vs COMSOL 1.871 mm");
    assert_rel_close(w_fine, pt0.target_mm, 0.007, "hinged shell 155.1 N vs Sze et al. 1.846 mm");
    assert!(w_coarse > 0.0 && w_fine > 0.0, "expected positive downward shell deflection");
}

/// Snap-through of the hinged cylindrical shell followed with arc-length continuation: the computed equilibrium path
/// (load factor against centre deflection) must pass the published path points of the 8-point table, including the
/// first limit load (574.2 N at 11.9-12.1 mm), the snap-back branch to negative loads (-300.3 N and -381.3 N) and the
/// stiffening branch (1469.4 N at 33.3-33.4 mm). Two references per point: the COMSOL path values and the literature
/// targets (Sze et al.); the path is compared with each as a closeness in the normalised (w, load) plane,
/// d = sqrt((dw / 33.4 mm)^2 + (dP / 1851 N)^2) to the nearest segment of the computed polyline, because the path is
/// not a function of w or of the load (limit points and snap-back).
#[test]
fn hinged_cylindrical_shell_snap_through_path_matches_comsol_and_vm17() {
    let ds = load_dataset();
    let obj = temp_obj("arc");
    let r = run(&hinged_shell_project(12, 1.0, true, &obj), 0);
    let _ = std::fs::remove_file(&obj);
    let lam = channel(&r, "study", "load factor");
    let w: Vec<f64> = channel(&r, "Panel", "center displacement z").iter().map(|uz| -uz * 1000.0).collect();
    assert_eq!(lam.len(), w.len());
    assert!(lam.len() >= 20, "too few arc-length points: {}", lam.len());
    let lam_max = lam.iter().cloned().fold(f64::MIN, f64::max);
    let lam_min = lam.iter().cloned().fold(f64::MAX, f64::min);
    measure("lambda_max_path_n", lam_max, 1469.4);
    measure("lambda_min_path_n", lam_min, -381.3);

    // distance (normalised plane) from a point to the polyline
    let (w_scale, p_scale) = (33.4_f64, 1851.0_f64);
    let dist = |wr: f64, pr: f64| -> f64 {
        let mut best = f64::MAX;
        for k in 0..lam.len() - 1 {
            let (x0, y0) = (w[k] / w_scale, lam[k] / p_scale);
            let (x1, y1) = (w[k + 1] / w_scale, lam[k + 1] / p_scale);
            let (px, py) = (wr / w_scale, pr / p_scale);
            let (dx, dy) = (x1 - x0, y1 - y0);
            let l2 = dx * dx + dy * dy;
            let t = if l2 > 0.0 { (((px - x0) * dx + (py - y0) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
            best = best.min((px - x0 - t * dx).hypot(py - y0 - t * dy));
        }
        best
    };
    // The distances of the eight published path points to the computed path are 0.0001 to 0.0148 of the normalised plane
    // (largest at the two points of the steepest branch, 1.4 % of the plane, about 0.5 mm or 27 N); limit 0.03 (2x).
    for (k, pt) in ds.vm17_and_comsol_postbuckling_shell.comsol_path_points.iter().enumerate() {
        let d_comsol = dist(pt.comsol_mm, pt.load_n);
        let d_target = dist(pt.target_mm, pt.load_n);
        measure(&format!("dist_comsol_pt{k}"), d_comsol, 0.0);
        measure(&format!("dist_target_pt{k}"), d_target, 0.0);
        assert!(
            d_comsol < 0.03,
            "path point {k} ({} N, COMSOL {} mm): nearest computed path point is {d_comsol:.4} (normalised) away",
            pt.load_n,
            pt.comsol_mm
        );
        assert!(
            d_target < 0.03,
            "path point {k} ({} N, literature {} mm): nearest computed path point is {d_target:.4} (normalised) away",
            pt.load_n,
            pt.target_mm
        );
    }
    // The path must contain the snap-back to negative loads and the final stiffening branch.
    // Observed minimum -358.7 N (+22.6 N above the published -381.3 N); limit 40 N (1.8x).
    assert!((lam_min + 381.3).abs() < 40.0, "snap-back minimum load {lam_min} N vs published -381.3 N");
    assert!(lam_max > 1400.0, "path does not reach the stiffening branch: maximum load {lam_max} N (published 1469.4 N)");
}

#[test]
fn vm309_cruciform_torsional_buckling_matches_mapdl() {
    let ds = load_dataset();
    let vm = &ds.vm309_cruciform_torsional_buckling;
    let g = &vm.geometry_cm;
    let m = &vm.material;

    // Convert cm / kN units to SI (m / N).
    let l = g.l * 1.0e-2;
    let area = g.area * 1.0e-4;
    let ip = g.ip * 1.0e-8;
    let iyy = 0.5 * ip;
    let izz = 0.5 * ip;
    let j = g.j_cm4 * 1.0e-8;
    let iw = g.iw_cm6 * 1.0e-12;
    let e = m.e_kn_cm2 * 1.0e7;
    let g_mod = m.g_kn_cm2 * 1.0e7;

    let mut sim = omp::chrono::Sim::new(false).expect("create Sim for VM309 Vlasov buckling");
    // Warping-free pinned-pinned (bc_kind = 0), p_ref = 1000 N so load factors are directly in kN.
    let modes_kn = sim
        .buckling_solve_vlasov([l, e, g_mod, area, iyy, izz, j, iw, ip], None, 0, 40, 1000.0, 3)
        .expect("VM309 Vlasov torsional buckling");
    assert_eq!(modes_kn.len(), 3, "expected 3 torsional buckling modes");
    for k in 0..3 {
        let tgt = vm.target_modes_kn[k];
        let mapdl = vm.mapdl_beam189_modes_kn[k];
        println!(
            "VM309 mode {}: OMP={:.3} kN vs target={tgt:.3} kN ({:.4}%), MAPDL BEAM189={mapdl:.3} kN ({:.4}%)",
            k + 1,
            modes_kn[k],
            rel(modes_kn[k], tgt) * 100.0,
            rel(modes_kn[k], mapdl) * 100.0
        );
        assert_rel_close(modes_kn[k], tgt, 0.002, &format!("VM309 mode {} vs analytical", k + 1));
        assert_rel_close(modes_kn[k], mapdl, 0.002, &format!("VM309 mode {} vs MAPDL BEAM189", k + 1));
    }
}
