//! Cross-solver external-flow comparisons against Ansys Fluent 2026 R1, Ansys CFX 2026 R1,
//! Ansys LS-DYNA 2026 R1, and COMSOL Multiphysics 6.4:
//!
//! 1. **LS-DYNA `fluid-003` (2D cylinder in channel at Re = 20)**:
//!    - LS-DYNA: C_D = 5.570 (target 5.580), C_L = 0.0108 (target 0.0107).
//!    - Solved in OMP with `omp::pde::fvm::FlowSolver` on two unstructured triangular meshes.
//! 2. **COMSOL gallery 110931 (zero-pressure-gradient 2D turbulent flat plate, L = 2 m, U = 68 m/s)**:
//!    - COMSOL 6.4 mean skin-friction drag coefficient C_F = 0.003157 (textbook Kármán–Schoenherr /
//!      Schlichting range 0.0030–0.0031 at Re_L ≈ 8.6 × 10⁶).
//!    - Solved in OMP with `omp::pde::fvm::FlowSolver` (`Turbulence::KOmegaSst`, automatic wall
//!      treatment) on `cases::flat_plate`.
//! 3. **Fluent / CFX `VMFL023` (2D cylinder vortex shedding at Re = 100; gated on `require_lbm()`)**:
//!    - Strouhal number: Fluent 0.178, CFX 0.167, literature target 0.165.
//!    - Checked with the cylinder of `cfd_cylinder_2d` in a tunnel 64 D high (D2Q9 LBM, 24 cells per diameter and the
//!      default refinement box around the cylinder).
//! 4. **Fluent `VMFL036` (sphere drag at Re = 100; gated on `require_lbm()` + `skip_if_slow`)**:
//!    - Fluent C_D = 1.0875 (target 1.0895). Checked via 3D D3Q19 LBM (`cfd_domain`).
//!
//! Removed from this file: the COMSOL `cfd.ahmed_body` (25 degree slant, C_D = 0.324) comparison. The omp run was a
//! square-back box (the test geometry helpers build boxes, cylinders and spheres only; the slant needs a CAD or mesh asset) and was only held to a plausibility window
//! (0.20 < C_D < 1.25), not compared with the COMSOL value; the dataset entry is dropped with it.
//!
//! Reference provenance:
//! - Ansys Fluent / CFX / LS-DYNA 2026 R1:
//!   - VMFL023: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL023.html
//!   - VMFL036: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL036.html
//!   - LS-DYNA fluid-003: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/lsdyna_vm/vm-lsdyna-fluid-003.html
//! - COMSOL Multiphysics 6.4:
//!   - Flat plate (gallery 110931): https://www.comsol.com/model/110931
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/external_flow.json` (informational only;
//!   never asserted on).

use crate::common::*;
use omp::pde::fvm::cases;
use omp::pde::fvm::mesh::{V3, triangles_2d};
use omp::pde::fvm::ops::GradScheme;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};
use serde::Deserialize;

#[derive(Deserialize)]
struct Vmfl023Ref {
    target_strouhal: f64,
    fluent_strouhal: f64,
    cfx_strouhal: f64,
}

#[derive(Deserialize)]
struct Vmfl036Ref {
    reynolds: f64,
    target_cd: f64,
    fluent_cd: f64,
}

#[derive(Deserialize)]
struct Fluid003Ref {
    target_cd: f64,
    lsdyna_cd: f64,
    target_cl: f64,
    lsdyna_cl: f64,
}

#[derive(Deserialize)]
struct FlatPlateParams {
    length_m: f64,
    u_inf_m_s: f64,
}

#[derive(Deserialize)]
struct FlatPlateRef {
    parameters: FlatPlateParams,
    comsol_mean_cf: f64,
}

#[derive(Deserialize)]
struct ExtCases {
    vmfl023_cylinder_re100: Vmfl023Ref,
    vmfl036_sphere_drag_re100: Vmfl036Ref,
    lsdyna_fluid003_channel_cylinder_re20: Fluid003Ref,
    comsol_flat_plate_110931: FlatPlateRef,
}

#[derive(Deserialize)]
struct ExtDataset {
    cases: ExtCases,
}

fn load_dataset() -> ExtDataset {
    cross_solver::parse_typed("external_flow", include_str!("data/external_flow.json"))
}

#[test]
fn lsdyna_fluid003_channel_cylinder_and_comsol_flat_plate_110931() {
    let data = load_dataset();

    // --- 1. LS-DYNA fluid-003 (DFG 2D-1 cylinder in channel at Re = 20) ---
    let f03 = &data.cases.lsdyna_fluid003_channel_cylinder_re20;
    let solve_cyl20 = |h_outer: f64, h_inner: f64| -> (f64, f64) {
        let (l, h, d, r, cx, cy, rho, mu, u_mean) = (2.2, 0.41, 0.10, 0.05, 0.20, 0.20, 1.0, 1e-3, 0.20);
        let fe_part = shell(
            vec![
                union(Shape::Rect { center: [0.5 * l, 0.5 * h], size: [l, h], angle: 0.0 }),
                subtract(Shape::Circle { center: [cx, cy], r }),
            ],
            vec![],
        );
        let fm = omp::fe::mesh2d::mesh(
            &fe_part,
            &MeshParams { shape: ElemShape::Tri3, size: h_outer, min_size: h_inner, growth: 1.2 },
        )
        .unwrap();
        let pts: Vec<[f64; 2]> = fm.nodes.iter().map(|p| [p[0], p[1]]).collect();
        let tris: Vec<[usize; 3]> = fm.elems.iter().map(|e| [e[0] as usize, e[1] as usize, e[2] as usize]).collect();
        let tol = 1e-5;
        let mesh = triangles_2d(&pts, &tris, 1.0)
            .build(
                &move |c: V3, _n: V3| {
                    if c[0] < tol {
                        "inlet".into()
                    } else if c[0] > l - tol {
                        "outlet".into()
                    } else if c[1] < tol || c[1] > h - tol {
                        "wall".into()
                    } else {
                        "cylinder".into()
                    }
                },
                &[],
            )
            .unwrap();
        let bcs: Vec<PatchBc> = mesh
            .patches
            .iter()
            .map(|p| match p.name.as_str() {
                "inlet" => PatchBc::Inlet {
                    u: p.faces()
                        .map(|f| {
                            let y = mesh.face_center[f][1] / h;
                            [6.0 * u_mean * y * (1.0 - y), 0.0, 0.0]
                        })
                        .collect(),
                    k: 0.0,
                    omega: 1.0,
                    t: 0.0,
                },
                "outlet" => PatchBc::Outlet { p: 0.0 },
                _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
            })
            .collect();
        let set = Settings {
            rho,
            mu,
            grad_p: GradScheme::LeastSquares,
            alpha_u: 0.7,
            n_nonorth: 2,
            ..Settings::default()
        };
        let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [u_mean, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();
        let (it, conv) = s.solve_steady(3000, 1e-6, &mut |_, _| true);
        assert!(conv, "LS-DYNA fluid-003 FVM did not converge in {it} iterations");
        let cp = s.mesh.patch("cylinder").unwrap();
        let bv_p = s.boundary_values(3);
        let ni = s.mesh.n_internal;
        let (mut fx, mut fy) = (0.0, 0.0);
        for f in s.mesh.patches[cp].faces() {
            let pf = rho * bv_p[f - ni];
            let sf = s.mesh.sf[f];
            let tau = s.wall_shear(f);
            let area = s.mesh.mag_sf[f];
            fx += pf * sf[0] + tau[0] * area;
            fy += pf * sf[1] + tau[1] * area;
        }
        let q = 0.5 * rho * u_mean * u_mean * d;
        (fx / q, fy / q)
    };
    // Fine cylinder boundary mesh (min_size = 2 mm -> ~157 edges around D = 100 mm) resolves the
    // small 5 mm off-center asymmetry lift signal (C_L = +0.0106, ~0.19% of C_D = 5.58).
    let (cd_c, cl_c) = solve_cyl20(0.030, 0.0035);
    let (cd_f, cl_f) = solve_cyl20(0.025, 0.0020);
    println!(
        "LS-DYNA fluid-003 (Re=20): C_D coarse={cd_c:.4} fine={cd_f:.4} (LS-DYNA {:.3}, target {:.3}), \
         C_L coarse={cl_c:.5} fine={cl_f:.5} (LS-DYNA {:.4}, target {:.4})",
        f03.lsdyna_cd, f03.target_cd, f03.lsdyna_cl, f03.target_cl
    );
    measure("cyl2d_cd_vs_lsdyna", cd_f, f03.lsdyna_cd);
    measure("cyl2d_cd_vs_target", cd_f, f03.target_cd);
    measure("cyl2d_cl_vs_lsdyna", cl_f, f03.lsdyna_cl);
    // Observed C_D -0.71 % (LS-DYNA) and -0.89 % (target), C_L -9.5 % of the published 0.0108 (the small asymmetry of the
    // 5 mm off-centre cylinder, 0.19 % of C_D). Limits 1.5 % on C_D (1.7x) and 15 % on C_L (1.6x).
    assert!(rel(cd_f, f03.lsdyna_cd) < 0.015, "C_D={cd_f:.4} vs LS-DYNA {:.3}", f03.lsdyna_cd);
    assert!(rel(cd_f, f03.target_cd) < 0.015, "C_D={cd_f:.4} vs target {:.3}", f03.target_cd);
    assert!(rel(cl_f, f03.lsdyna_cl) < 0.15, "C_L={cl_f:.5} vs LS-DYNA {:.4}", f03.lsdyna_cl);
    assert!(cl_f > 0.006 && cl_f < 0.016, "C_L={cl_f:.5} vs LS-DYNA {:.4}", f03.lsdyna_cl);

    // --- 2. COMSOL gallery 110931: 2D turbulent flat plate (L = 2 m, U = 68 m/s, air 300 K) ---
    // Use a short 0.05 m upstream slip section, y1 = 1e-5 m (y+ ~ 0.8), and inlet eddy-viscosity
    // ratio nu_t/nu = 100 (ell ~ 0.7 mm, Tu = 5%) so free-stream k does not decay below 1% before
    // the leading edge and SST develops a turbulent boundary layer from x ≈ 0 like Algebraic y+.
    let fp = &data.cases.comsol_flat_plate_110931;
    let l_p = fp.parameters.length_m;
    let u_inf = fp.parameters.u_inf_m_s;
    let rho_air = 1.1766;
    let mu_air = 1.846e-5;
    let nu_air = mu_air / rho_air;
    let mesh_fp = cases::flat_plate(0.05, l_p, 0.5, 8, 110, 68, 1.0e-5, 2e-3, 1.0).unwrap();
    let k_in = 1.5 * (0.05 * u_inf).powi(2);
    let w_in = k_in / (100.0 * nu_air);
    let bcs_fp: Vec<PatchBc> = mesh_fp
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet { u: vec![[u_inf, 0.0, 0.0]; p.size], k: k_in, omega: w_in, t: 0.0 },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            "wall" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
            _ => PatchBc::Symmetry,
        })
        .collect();
    let set_fp = Settings {
        rho: rho_air,
        mu: mu_air,
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        alpha_u: 0.85,
        ..Settings::default()
    };
    let mut s_fp =
        FlowSolver::new(mesh_fp, set_fp, bcs_fp, Init { u: [u_inf, 0.0, 0.0], p: 0.0, k: k_in, omega: w_in, t: 0.0 })
            .unwrap();
    let (it_fp, conv_fp) = s_fp.solve_steady(3500, 1e-5, &mut |_, _| true);
    assert!(conv_fp, "COMSOL 110931 flat plate did not converge in {it_fp} iterations");
    let wp = s_fp.mesh.patch("wall").unwrap();
    let drag_force: f64 = s_fp.mesh.patches[wp].faces().map(|f| s_fp.wall_shear(f)[0] * s_fp.mesh.mag_sf[f]).sum();
    let cf_mean = drag_force / (0.5 * rho_air * u_inf * u_inf * l_p);
    println!(
        "COMSOL 110931 flat plate (Re_L={:.2e}): OMP SST mean Cf={cf_mean:.5} \
         (COMSOL Algebraic y+ {:.5}, err {:.2}%)",
        u_inf * l_p / nu_air,
        fp.comsol_mean_cf,
        100.0 * rel(cf_mean, fp.comsol_mean_cf)
    );
    measure("flat_plate_cf", cf_mean, fp.comsol_mean_cf);
    // Observed -8.8 % (k-omega SST against COMSOL's algebraic y+ model, leading-edge development); the 10 % limit stays
    // (1.1x, not widened).
    assert!(
        rel(cf_mean, fp.comsol_mean_cf) < 0.10,
        "flat-plate mean Cf={cf_mean:.5} vs COMSOL {:.5}",
        fp.comsol_mean_cf
    );
}

#[test]
fn vmfl023_cylinder_re100_strouhal_lbm() {
    if !require_lbm() {
        return;
    }
    let data = load_dataset();
    let v23 = &data.cases.vmfl023_cylinder_re100;

    // The comparison values are for a cylinder in an unbounded stream (the target is the unconfined value of the
    // literature), so the cylinder of the example `cfd_cylinder_2d` (D = 10 mm, U = 0.15 m/s) is put in a tunnel 64 D
    // high instead of the example's 16 D: with its 1/16 blockage the grid-converged Strouhal number is 0.170.
    let (d, u_inf) = (0.01, 0.15);
    let mut bld = B::new("VMFL023 cylinder Re=100", "");
    let dom = bld.add(
        "cfd_domain",
        "Wind tunnel",
        320.0,
        260.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(1536)), // 40 D x 64 D at 24 cells/D
            ("u_inf", f(FnSpec::Const { v: u_inf })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("frame_px", i(32)),
        ],
    );
    bld.set_geom(dom, rect_asset("Wind tunnel", [0.0, 0.0], [40.0 * d, 64.0 * d], 0.0));
    let cyl = bld.add("cfd_body", "Cylinder", 120.0, 100.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(cyl, circle_asset("Cylinder", [-10.0 * d, 0.05 * d], 0.5 * d));
    bld.con(cyl, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 10.0;
    p.study.dt = 5e-3;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let lift = channel(&r, "Cylinder", "lift");
    let n0 = r.time.iter().position(|t| *t >= 4.0).unwrap();
    let per = period(&r.time[n0..], &lift[n0..], r.time[n0]);
    let st = d / (per * u_inf);
    println!(
        "VMFL023 cylinder Re=100: OMP D2Q9 St={st:.4} (CFX {:.3}, Fluent {:.3}, target {:.3})",
        v23.cfx_strouhal, v23.fluent_strouhal, v23.target_strouhal
    );
    measure("strouhal_vs_cfx", st, v23.cfx_strouhal);
    measure("strouhal_vs_fluent", st, v23.fluent_strouhal);
    measure("strouhal_vs_target", st, v23.target_strouhal);
    // Observed St 0.1667 with the domain's default refinement box around the cylinder (48 cells/D inside it): -0.2 %
    // against CFX (0.167), +1.0 % against the target (0.165) and -6.3 % against Fluent (0.178, not asserted: the
    // published values themselves spread by 8 %); on the 24-cell lattice alone it was 0.1676 (+0.4 %, +1.6 %, -5.8 %).
    // The shedding period is read from the lift signal after 4 s, which moves by a fraction of a percent with the
    // lattice noise; limits 1 % (CFX) and 2.5 % (target). The example's own tunnel (16 D high) gives 0.1689 at 16 cells/D and 0.1700 when the grid is
    // refined, 1.1 to 1.8 % above CFX: its blockage, which the staircase wall of the former run happened to offset.
    assert!(rel(st, v23.cfx_strouhal) < 0.01, "St={st:.4} vs CFX {:.3}", v23.cfx_strouhal);
    assert!(rel(st, v23.target_strouhal) < 0.025, "St={st:.4} vs target {:.3}", v23.target_strouhal);
}

#[test]
fn vmfl036_sphere_re100_3d_lbm() {
    if skip_if_slow("external_flow 3D LBM (VMFL036 sphere Re=100)") || !require_lbm() {
        return;
    }
    let data = load_dataset();

    // VMFL036: 3D sphere drag at Re = 100 (Fluent 1.0875 vs target 1.0895)
    let v36 = &data.cases.vmfl036_sphere_drag_re100;
    let (d, nu) = (0.02, 1.516e-5);
    let u_inf = v36.reynolds * nu / d;
    let mut bld = B::new("VMFL036 sphere Re=100", "");
    let dom = bld.add(
        "cfd_domain",
        "Tunnel",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(144)), // 12D x 6D x 6D at 12 cells/D
            ("u_inf", f(FnSpec::Const { v: u_inf })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("u_lat", n(0.06)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Far field (free stream)")),
            ("bc_z", ch("Far field (free stream)")),
            ("frame_px", i(32)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Tunnel", [0.0; 3], [12.0 * d, 6.0 * d, 6.0 * d], [0.0; 3]));
    let sph = bld.add("cfd_body", "Sphere", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(sph, sphere_asset("Sphere", [-2.5 * d, 0.0, 0.0], 0.5 * d));
    bld.con(sph, "domain", dom, "objects");
    let mut p_s = bld.p;
    p_s.study.kind = StudyKind::Transient;
    p_s.study.gravity = [0.0; 3];
    p_s.study.t_end = 4.0;
    p_s.study.dt = 0.05;
    p_s.study.out_dt = 0.05;
    let r_s = run(&p_s, 0);
    let cd_s = channel(&r_s, "Sphere", "drag coefficient C_d");
    let n0 = cd_s.len() * 2 / 3;
    let cd_mean = cd_s[n0..].iter().sum::<f64>() / (cd_s.len() - n0) as f64;
    println!(
        "VMFL036 sphere Re=100: OMP D3Q19 C_D={cd_mean:.4} (Fluent {:.4}, target {:.4}, err {:.1}%)",
        v36.fluent_cd,
        v36.target_cd,
        100.0 * rel(cd_mean, v36.fluent_cd)
    );
    measure("sphere_cd_vs_fluent", cd_mean, v36.fluent_cd);
    measure("sphere_cd_vs_target", cd_mean, v36.target_cd);
    // Observed +5.1 % (Fluent) and +4.9 % (target) with the domain's default refinement box around the sphere (24
    // cells/D inside it), interpolated walls, a sphere tessellated to the lattice and no subgrid model (cell Reynolds
    // number 8.3, where the automatic setting leaves it off). On the 12-cell lattice alone: +9.1 %, +10.9 % with the
    // model on and a coarser sphere, +16.8 % with the staircase wall. What remains is mostly the 6D cross-section with
    // a prescribed-velocity far field, which confines the flow like a slip tunnel (area ratio 2.2 %, a few percent of
    // drag). The limit is 8 % (1.6x).
    assert!(rel(cd_mean, v36.fluent_cd) < 0.08, "sphere C_D={cd_mean:.4} vs Fluent {:.4}", v36.fluent_cd);
}
