//! Cross-solver heat conduction, surface-to-surface radiation, and phase-change comparisons
//! against COMSOL Multiphysics 6.4, Ansys Mechanical APDL 2026 R1, and Ansys Fluent 2026 R1.
//!
//! Reference provenance:
//! - COMSOL Multiphysics 6.4:
//!   - `mph.heat_radiation_1d` (NAFEMS T2): https://doc.comsol.com/6.4/doc/com.comsol.help.models.mph.heat_radiation_1d/models.mph.heat_radiation_1d.pdf
//!   - `mph.heat_convection_2d` (NAFEMS T4): https://doc.comsol.com/6.4/doc/com.comsol.help.models.mph.heat_convection_2d/models.mph.heat_convection_2d.pdf
//!   - `heat.cylinder_conduction`: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.cylinder_conduction/models.heat.cylinder_conduction.pdf
//!   - `mph.heat_transient_axi`: https://doc.comsol.com/6.4/doc/com.comsol.help.models.mph.heat_transient_axi/models.mph.heat_transient_axi.pdf
//!   - `heat.shell_conduction`: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.shell_conduction/models.heat.shell_conduction.pdf
//!   - `heat.cavity_radiation`: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.cavity_radiation/models.heat.cavity_radiation.pdf
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM147 (conical frustum radiation): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM147.html
//!   - VM192 (billet radiation cooling): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM192.html
//!   - VM104 (liquid-solid freezing slab): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM104.html
//! - Ansys Fluent 2026 R1:
//!   - VMFL050 (transient semi-infinite slab): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL050.html
//!   - VMFL059 (composite solid block): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL059.html
//! - COMSOL Multiphysics 6.2 Application Library models heat_radiation_1d, heat_convection_2d,
//!   cylinder_conduction, heat_transient_axi, shell_conduction and cavity_radiation: stored solutions
//!   evaluated with COMSOL 6.2.0.339 on 2026-12-17 (nothing re-solved); the same models are published at
//!   the gallery pages `https://www.comsol.com/model/<id>` named per case in the data file (266, 265, 453,
//!   267, 478, 447). The values are recorded per case under `comsol62_stored_solution` with more digits
//!   than the printed documents; the 6.4 values stay as published.
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/conduction_and_radiation.json` (informational
//!   only; never asserted on).

use crate::common::*;
use omp::model::SteppingMode;
use omp::pde::assembly::{assemble_scalar, point_value, transient_bdf2};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};
use omp::radiation::{Enclosure, ViewFactors};
use serde::Deserialize;
use std::f64::consts::{FRAC_PI_2, PI};

#[derive(Deserialize)]
struct ScalarPairK<S> {
    target_k: f64,
    solver_k: f64,
    comsol62_stored_solution: S,
}

#[derive(Deserialize)]
struct ScalarPairC<S> {
    target_c: f64,
    solver_c: f64,
    comsol62_stored_solution: S,
}

/// Stored COMSOL 6.2 solution of heat_radiation_1d: temperature at x = 0.1 m.
#[derive(Deserialize)]
struct Stored62Rad1d {
    t_x0p1_k: f64,
}

/// Stored COMSOL 6.2 solution of heat_convection_2d: temperature at (0.6, 0.2).
#[derive(Deserialize)]
struct Stored62Conv2d {
    t_0p6_0p2_degc: f64,
}

/// Stored COMSOL 6.2 solution of cylinder_conduction: probe value and field maximum.
#[derive(Deserialize)]
struct Stored62Cylinder {
    t_0p04_0p04_k: f64,
    field_max_k: f64,
}

/// Stored COMSOL 6.2 solution of heat_transient_axi: value at 190 s and the temperature history
/// at (r, z) = (0.1, 0.3) m sampled every `curve_dt_s` from t = 0.
#[derive(Deserialize)]
struct Stored62Axi {
    t_190s_degc: f64,
    curve_dt_s: f64,
    curve_k: Vec<f64>,
}

/// Stored COMSOL 6.2 solution of shell_conduction: temperature at point 3.
#[derive(Deserialize)]
struct Stored62Shell {
    t_point3_k: f64,
}

/// Stored COMSOL 6.2 solution of cavity_radiation: normal conductive flux integrated over side 1 and
/// the line integrals of T/3 (side 2, 3 m) and T/5 (side 3, 5 m), i.e. the mean outer-wall temperatures.
#[derive(Deserialize)]
struct Stored62Cavity {
    q1_normal_flux_line_integral_w_m: f64,
    t2_line_integral_over_3_m_k: f64,
    t3_line_integral_over_5_m_k: f64,
}

#[derive(Deserialize)]
struct CavityRadRef {
    target_t2_k: f64,
    solver_t2_k: f64,
    target_t3_k: f64,
    solver_t3_k: f64,
    target_q1_w_m: f64,
    solver_q1_w_m: f64,
    comsol62_stored_solution: Stored62Cavity,
}

#[derive(Deserialize)]
struct Vm147Ref {
    target_t1_k: f64,
    solver_t1_k: f64,
}

#[derive(Deserialize)]
struct Vm192Ref {
    time_hr: f64,
    target_tb_rankine: f64,
    solver_tb_rankine: f64,
}

#[derive(Deserialize)]
struct Vm104Ref {
    target_tf_s: f64,
    solver_tf_min_s: f64,
    solver_tf_max_s: f64,
}

#[derive(Deserialize)]
struct Vmfl050Ref {
    target_wall_k: f64,
    solver_wall_k: f64,
    target_150mm_k: f64,
    solver_150mm_k: f64,
}

#[derive(Deserialize)]
struct Vmfl059Ref {
    target_cooled_k: f64,
    solver_cooled_k: f64,
    target_adiabatic_k: f64,
    solver_adiabatic_k: f64,
}

#[derive(Deserialize)]
struct ThermalCases {
    comsol_heat_radiation_1d: ScalarPairK<Stored62Rad1d>,
    comsol_heat_convection_2d: ScalarPairC<Stored62Conv2d>,
    comsol_cylinder_conduction: ScalarPairK<Stored62Cylinder>,
    comsol_heat_transient_axi: ScalarPairC<Stored62Axi>,
    comsol_shell_conduction: ScalarPairK<Stored62Shell>,
    comsol_cavity_radiation: CavityRadRef,
    mapdl_vm147_cone_radiation: Vm147Ref,
    mapdl_vm192_billet_cooling: Vm192Ref,
    mapdl_vm104_freezing_slab: Vm104Ref,
    fluent_vmfl050_semi_infinite_slab: Vmfl050Ref,
    fluent_vmfl059_composite_block: Vmfl059Ref,
}

#[derive(Deserialize)]
struct ThermalDataset {
    cases: ThermalCases,
}

fn load_dataset() -> ThermalDataset {
    serde_json::from_str(include_str!("data/conduction_and_radiation.json"))
        .expect("parse conduction_and_radiation.json")
}

#[test]
fn comsol_nafems_radiation_convection_axisymmetric_and_shell() {
    let data = load_dataset();
    let cs = &data.cases;

    // --- 1. COMSOL mph.heat_radiation_1d (NAFEMS T2): L = 0.1 m, k = 55.563, T(0) = 1000 K, eps = 0.98, T_env = 300 K ---
    let run_t2 = |h: f64| -> f64 {
        let mut bld = B::new("NAFEMS T2 radiation", "");
        let bar = bld.add(
            "fe_solid",
            "Bar",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermal (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(h)),
                ("min_size", n(h)),
                ("k", n(55.563)),
                ("rho", n(1000.0)),
                ("cp", n(100.0)),
                ("T0", n(1000.0)),
            ],
        );
        bld.set_fe(
            bar,
            solid_box(
                [0.0; 3],
                [0.1, 0.02, 0.02],
                vec![
                    plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                    plane_area("x1", [0.1, 0.0, 0.0], [1.0, 0.0, 0.0]),
                ],
            ),
        );
        let tb = bld.add("temperature_bc", "Left", 100.0, 100.0, &[("T", f(FnSpec::Const { v: 1000.0 }))]);
        bld.con(tb, "surface", bar, "x0");
        let rad = bld.add(
            "radiation_bc",
            "RightRad",
            500.0,
            100.0,
            &[("Tenv", f(FnSpec::Const { v: 300.0 })), ("emissivity", n(0.98))],
        );
        bld.con(rad, "surface", bar, "x1");
        let mut prj = bld.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.substeps.mode = SteppingMode::Fixed;
        prj.study.integrator = Integrator::EulerImplicit;
        prj.study.gravity = [0.0; 3];
        prj.study.t_end = 400.0;
        prj.study.dt = 10.0;
        prj.study.out_dt = 50.0;
        let r = run(&prj, 0);
        last(&r, "Bar", "x1 temperature mean")
    };
    let t2_c = run_t2(0.02);
    let t2_f = run_t2(0.01);
    println!(
        "COMSOL mph.heat_radiation_1d (NAFEMS T2): coarse={t2_c:.3} K fine={t2_f:.3} K \
         (agrees with COMSOL {:.3} K within {:.4}%, NAFEMS {:.1} K within {:.4}%)",
        cs.comsol_heat_radiation_1d.solver_k,
        100.0 * rel(t2_f, cs.comsol_heat_radiation_1d.solver_k),
        cs.comsol_heat_radiation_1d.target_k,
        100.0 * rel(t2_f, cs.comsol_heat_radiation_1d.target_k),
    );
    assert!(rel(t2_f, cs.comsol_heat_radiation_1d.solver_k) < 1.0e-3);
    assert!(rel(t2_f, cs.comsol_heat_radiation_1d.target_k) < 1.0e-3);
    // Stored COMSOL 6.2 solution (926.96716 K): same 0.1% (0.93 K) tolerance, set by the 1 cm hexahedral
    // mesh and the 10 s implicit-Euler march to steady state (L^2/alpha = 18 s, 400 s run).
    let st_t2 = cs.comsol_heat_radiation_1d.comsol62_stored_solution.t_x0p1_k;
    assert!(rel(t2_f, st_t2) < 1.0e-3, "T2 x=0.1 m: {t2_f} K vs stored COMSOL 6.2 {st_t2} K");
    assert!((t2_f - t2_c).abs() < 0.05);

    // --- 2. COMSOL mph.heat_convection_2d (NAFEMS T4): 0.6 x 1.0 m, k = 52, T(y=0) = 100 C, h = 750 to 0 C on right & top ---
    let run_t4 = |nx: usize, ny: usize| -> f64 {
        let m = SimplexMesh::rectangle(0.0, 0.0, 0.6, 1.0, nx, ny).unwrap();
        let sp = Space::new(&m, SpaceKind::P2);
        let pde = ScalarPde::<f64>::poisson(Coef::constant(52.0), Coef::zero())
            .with_bc(2, Bc::Dirichlet(Coef::constant(100.0)))
            .with_bc(1, Bc::Robin { q: Coef::constant(750.0), u_inf: Coef::constant(0.0) })
            .with_bc(3, Bc::Robin { q: Coef::constant(750.0), u_inf: Coef::constant(0.0) });
        let u = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap().solve().unwrap();
        point_value(&m, &sp, &u, [0.6, 0.2, 0.0]).unwrap()
    };
    let t4_c = run_t4(9, 15);
    let t4_f = run_t4(18, 30);
    println!(
        "COMSOL mph.heat_convection_2d (NAFEMS T4): coarse={t4_c:.4} C fine={t4_f:.4} C \
         (agrees with COMSOL {:.3} C within {:.3}%, NAFEMS {:.2} C within {:.3}%)",
        cs.comsol_heat_convection_2d.solver_c,
        100.0 * rel(t4_f, cs.comsol_heat_convection_2d.solver_c),
        cs.comsol_heat_convection_2d.target_c,
        100.0 * rel(t4_f, cs.comsol_heat_convection_2d.target_c),
    );
    assert!(rel(t4_f, cs.comsol_heat_convection_2d.solver_c) < 5.0e-3);
    assert!(rel(t4_f, cs.comsol_heat_convection_2d.target_c) < 5.0e-3);
    // Stored COMSOL 6.2 solution (18.26504 C): same 0.5% (0.09 K) tolerance as the printed value.
    let st_t4 = cs.comsol_heat_convection_2d.comsol62_stored_solution.t_0p6_0p2_degc;
    assert!(rel(t4_f, st_t4) < 5.0e-3, "T4 (0.6, 0.2) m: {t4_f} C vs stored COMSOL 6.2 {st_t4} C");
    assert!((t4_f - t4_c).abs() < 0.05);

    // --- 3. COMSOL heat.cylinder_conduction: axisymmetric r in [0.02, 0.10], z in [0, 0.14], k = 52 ---
    // Heated inner segment r = 0.02, z in [0.04, 0.10] with q = 5e5 W/m^2; outer r = 0.10 and ends z = 0, 0.14 at 273.15 K.
    let run_cyl = |nr: usize, nz: usize| -> (f64, f64) {
        let mut m = SimplexMesh::rectangle(0.02, 0.0, 0.08, 0.14, nr, nz).unwrap();
        m.tag_boundary(vec!["flux".into(), "fixed".into(), "insulated".into()], |c, _| {
            if (c[0] - 0.02).abs() < 1e-9 {
                if c[1] > 0.04 && c[1] < 0.10 { 0 } else { 2 }
            } else {
                1
            }
        });
        let sp = Space::new(&m, SpaceKind::P2);
        let pde = ScalarPde::<f64>::poisson(Coef::field(|a: &At| 52.0 * a.x[0]), Coef::zero())
            .with_bc(0, Bc::Neumann(Coef::field(|a: &At| 5.0e5 * a.x[0])))
            .with_bc(1, Bc::Dirichlet(Coef::constant(273.15)));
        let u = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap().solve().unwrap();
        // Field maximum over the P2 nodes: it sits on the heated wall at mid-height (z = 0.07 m), a node of both meshes.
        let u_max = u.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (point_value(&m, &sp, &u, [0.04, 0.04, 0.0]).unwrap(), u_max)
    };
    let (cyl_c, cyl_max_c) = run_cyl(8, 14);
    let (cyl_f, cyl_max_f) = run_cyl(16, 28);
    println!(
        "COMSOL heat.cylinder_conduction: coarse={cyl_c:.3} K fine={cyl_f:.3} K \
         (agrees with COMSOL {:.3} K within {:.3}%, NAFEMS {:.2} K within {:.3}%)",
        cs.comsol_cylinder_conduction.solver_k,
        100.0 * rel(cyl_f, cs.comsol_cylinder_conduction.solver_k),
        cs.comsol_cylinder_conduction.target_k,
        100.0 * rel(cyl_f, cs.comsol_cylinder_conduction.target_k),
    );
    assert!(rel(cyl_f, cs.comsol_cylinder_conduction.solver_k) < 2.0e-3);
    assert!(rel(cyl_f, cs.comsol_cylinder_conduction.target_k) < 2.0e-3);
    // Stored COMSOL 6.2 solution: probe 332.95594 K and field maximum 478.20282 K (at r = 0.02 m, z = 0.0709 m).
    // Same 0.2% (0.67 K / 0.96 K) tolerance as the printed probe value; the maximum is a smooth extremum of
    // the same P2 field, so it is not expected to be less accurate than the probe.
    let st_cyl = &cs.comsol_cylinder_conduction.comsol62_stored_solution;
    assert!(
        rel(cyl_f, st_cyl.t_0p04_0p04_k) < 2.0e-3,
        "cylinder probe: {cyl_f} K vs stored COMSOL 6.2 {} K",
        st_cyl.t_0p04_0p04_k
    );
    assert!(
        rel(cyl_max_f, st_cyl.field_max_k) < 2.0e-3,
        "cylinder field max: {cyl_max_f} K (coarse {cyl_max_c} K) vs stored COMSOL 6.2 {} K",
        st_cyl.field_max_k
    );
    assert!((cyl_f - cyl_c).abs() < 0.25);

    // --- 4. COMSOL mph.heat_transient_axi: r in [0, 0.3], z in [0, 0.4], k = 52, rho = 7850, cp = 460 ---
    // Initial 0 C, outer/end boundaries step to 1000 C at t = 0; probe (r = 0.1, z = 0.3) at t = 190 s.
    // The run continues to 380 s and records the probe at the checkpoint times, to compare with the stored
    // COMSOL 6.2 history. Both steps (5 s, 2.5 s) divide the checkpoint times, so they are hit exactly.
    const AXI_CHECKPOINTS_S: [f64; 5] = [50.0, 100.0, 190.0, 300.0, 380.0];
    let run_axi_t = |nr: usize, nz: usize, dt: f64| -> Vec<(f64, f64)> {
        let m = SimplexMesh::rectangle(0.0, 0.0, 0.3, 0.4, nr, nz).unwrap();
        let sp = Space::new(&m, SpaceKind::P2);
        let mut pde = ScalarPde::<f64>::poisson(Coef::field(|a: &At| 52.0 * a.x[0]), Coef::zero())
            .with_bc(1, Bc::Dirichlet(Coef::constant(1000.0)))
            .with_bc(2, Bc::Dirichlet(Coef::constant(1000.0)))
            .with_bc(3, Bc::Dirichlet(Coef::constant(1000.0)));
        pde.da = Coef::field(|a: &At| 7850.0 * 460.0 * a.x[0]);
        let u0 = vec![0.0; sp.ndof];
        let mut hist: Vec<(f64, f64)> = Vec::new();
        transient_bdf2(&m, &sp, &pde, &u0, 0.0, 380.0, dt, true, &mut |t, u| {
            if AXI_CHECKPOINTS_S.iter().any(|tc| (t - tc).abs() < 1e-6) {
                hist.push((t, point_value(&m, &sp, u, [0.1, 0.3, 0.0]).unwrap()));
            }
            true
        })
        .unwrap();
        hist
    };
    let at = |hist: &[(f64, f64)], t: f64| -> f64 {
        hist.iter().find(|(tt, _)| (tt - t).abs() < 1e-6).map(|(_, v)| *v).expect("checkpoint time reached")
    };
    let hist_c = run_axi_t(9, 12, 5.0);
    let hist_f = run_axi_t(15, 20, 2.5);
    let (axi_c, axi_f) = (at(&hist_c, 190.0), at(&hist_f, 190.0));
    println!(
        "COMSOL mph.heat_transient_axi (t=190 s): coarse={axi_c:.3} C fine={axi_f:.3} C \
         (agrees with COMSOL {:.3} C within {:.3}%, NAFEMS {:.1} C within {:.3}%)",
        cs.comsol_heat_transient_axi.solver_c,
        100.0 * rel(axi_f, cs.comsol_heat_transient_axi.solver_c),
        cs.comsol_heat_transient_axi.target_c,
        100.0 * rel(axi_f, cs.comsol_heat_transient_axi.target_c),
    );
    assert!(rel(axi_f, cs.comsol_heat_transient_axi.solver_c) < 5.0e-3);
    assert!(rel(axi_f, cs.comsol_heat_transient_axi.target_c) < 5.0e-3);
    assert!((axi_f - axi_c).abs() < 1.0);
    // Stored COMSOL 6.2 solution: 186.47348 C at 190 s, same 0.5% (0.93 K) tolerance as the printed value.
    let st_axi = &cs.comsol_heat_transient_axi.comsol62_stored_solution;
    assert!(
        rel(axi_f, st_axi.t_190s_degc) < 5.0e-3,
        "axisymmetric transient t = 190 s: {axi_f} C vs stored COMSOL 6.2 {} C",
        st_axi.t_190s_degc
    );
    // Stored COMSOL 6.2 history at 50, 100, 190, 300 and 380 s (K, sampled every 10 s). Absolute tolerance
    // 1 K: the P2 mesh (0.02 m) and BDF2 step (2.5 s) resolve the diffusion front to a few tenths of a kelvin,
    // and 1 K equals the existing tolerance at 190 s (0.5% of 186.5 C) and the coarse/fine spread allowed above.
    // The stored curve itself differs by up to 0.15 K from the exact separable series for the step-heated
    // cylinder (largest at 50 to 70 s), well inside this tolerance.
    for tc in AXI_CHECKPOINTS_S {
        let idx = (tc / st_axi.curve_dt_s).round() as usize;
        let ref_c = st_axi.curve_k[idx] - 273.15;
        let got = at(&hist_f, tc);
        println!("axisymmetric transient t = {tc:.0} s: omp {got:.3} C, stored COMSOL 6.2 {ref_c:.3} C");
        assert!((got - ref_c).abs() < 1.0, "axisymmetric transient t = {tc} s: {got} C vs stored COMSOL 6.2 {ref_c} C");
    }

    // --- 5. COMSOL heat.shell_conduction: quarter cylindrical shell R = 2/pi, h = 0.6 m, t = 0.01 m ---
    // Structured 3D curved Hexa 8 mesh: theta = 0 held at 373.15 K, z = 0.6 insulated, z = 0 and theta = pi/2
    // convecting with h = 750 W/(m^2*K) to 273.15 K. Target at s = 0.2 m (theta = pi/10), z = 0: 291.40 K.
    let run_shell = |nt: usize, nz: usize| -> f64 {
        let (r_mid, thick, h_z) = (2.0 / PI, 0.01_f64, 0.6_f64);
        let (r_in, r_out) = (r_mid - 0.5 * thick, r_mid + 0.5 * thick);
        let path = std::env::temp_dir()
            .join(format!("omp_shell_cond_{}_{nt}x{nz}.msh", std::process::id()))
            .to_string_lossy()
            .to_string();
        let id = |ir: usize, it: usize, iz: usize| (ir * (nt + 1) + it) * (nz + 1) + iz + 1;
        let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", 2 * (nt + 1) * (nz + 1));
        for ir in 0..=1 {
            let r = if ir == 0 { r_in } else { r_out };
            for it in 0..=nt {
                let th = FRAC_PI_2 * it as f64 / nt as f64;
                for iz in 0..=nz {
                    let z = h_z * iz as f64 / nz as f64;
                    s += &format!("{} {:.17e} {:.17e} {:.17e}\n", id(ir, it, iz), r * th.cos(), r * th.sin(), z);
                }
            }
        }
        s += &format!("$EndNodes\n$Elements\n{}\n", nt * nz);
        let mut eid = 0usize;
        for it in 0..nt {
            for iz in 0..nz {
                eid += 1;
                let n0 = id(0, it, iz);
                let n1 = id(1, it, iz);
                let n2 = id(1, it + 1, iz);
                let n3 = id(0, it + 1, iz);
                let n4 = id(0, it, iz + 1);
                let n5 = id(1, it, iz + 1);
                let n6 = id(1, it + 1, iz + 1);
                let n7 = id(0, it + 1, iz + 1);
                s += &format!("{eid} 5 2 0 1 {n0} {n1} {n2} {n3} {n4} {n5} {n6} {n7}\n");
            }
        }
        s += "$EndElements\n";
        std::fs::write(&path, s).expect("write shell conduction mesh");

        let th_p = 0.2 / r_mid; // arc length 0.2 m -> pi/10
        let mut bld = B::new("NAFEMS shell conduction", "");
        let sh = bld.add(
            "fe_solid",
            "Shell",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermal (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("k", n(52.0)),
                ("rho", n(8800.0)),
                ("cp", n(420.0)),
                ("T0", n(300.0)),
            ],
        );
        bld.set_fe(
            sh,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("hot_edge", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    plane_area("conv_z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    plane_area("conv_x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    near_area("probe", [r_mid * th_p.cos(), r_mid * th_p.sin(), 0.0]),
                ],
            },
        );
        let tb = bld.add("temperature_bc", "HotEdge", 100.0, 100.0, &[("T", f(FnSpec::Const { v: 373.15 }))]);
        bld.con(tb, "surface", sh, "hot_edge");
        let cv1 = bld.add(
            "convection_bc",
            "ConvZ0",
            500.0,
            60.0,
            &[("h", n(750.0)), ("Tinf", f(FnSpec::Const { v: 273.15 }))],
        );
        bld.con(cv1, "surface", sh, "conv_z0");
        let cv2 = bld.add(
            "convection_bc",
            "ConvX0",
            500.0,
            140.0,
            &[("h", n(750.0)), ("Tinf", f(FnSpec::Const { v: 273.15 }))],
        );
        bld.con(cv2, "surface", sh, "conv_x0");

        let mut prj = bld.p;
        // Multiphysics thermal parts require a Transient study marched to steady state
        // (diffusion time constant L^2 / (pi^2 * alpha) ~ 2600 s -> t_end = 80,000 s reaches steady state to < 1e-6).
        prj.study.kind = StudyKind::Transient;
        prj.study.substeps.mode = SteppingMode::Fixed;
        prj.study.integrator = Integrator::EulerImplicit;
        prj.study.gravity = [0.0; 3];
        prj.study.t_end = 80_000.0;
        prj.study.dt = 4_000.0;
        prj.study.out_dt = 20_000.0;
        let r = run(&prj, 0);
        let _ = std::fs::remove_file(&path);
        last(&r, "Shell", "probe temperature mean")
    };
    let sh_c = run_shell(10, 6);
    let sh_f = run_shell(20, 12);
    println!(
        "COMSOL heat.shell_conduction: coarse={sh_c:.3} K fine={sh_f:.3} K \
         (agrees with COMSOL {:.3} K within {:.3}%, NAFEMS {:.2} K within {:.3}%)",
        cs.comsol_shell_conduction.solver_k,
        100.0 * rel(sh_f, cs.comsol_shell_conduction.solver_k),
        cs.comsol_shell_conduction.target_k,
        100.0 * rel(sh_f, cs.comsol_shell_conduction.target_k),
    );
    // Tolerance: 0.5% (1.5 K) on 20x12 linear Hexa8 mesh of curved 10 mm shell
    assert!(rel(sh_f, cs.comsol_shell_conduction.solver_k) < 5.0e-3);
    assert!(rel(sh_f, cs.comsol_shell_conduction.target_k) < 5.0e-3);
    // Stored COMSOL 6.2 solution (291.40469 K at point 3): same 0.5% tolerance.
    let st_sh = cs.comsol_shell_conduction.comsol62_stored_solution.t_point3_k;
    assert!(rel(sh_f, st_sh) < 5.0e-3, "shell conduction point 3: {sh_f} K vs stored COMSOL 6.2 {st_sh} K");
    assert!((sh_f - sh_c).abs() < 2.0);
}

#[test]
fn cavity_and_cone_surface_to_surface_radiation_and_billet_cooling() {
    let data = load_dataset();
    let cs = &data.cases;

    // --- 6. COMSOL heat.cavity_radiation (3-4-5 right triangular cavity with 1-m copper walls) ---
    // Exact 2D Hottel crossed-string view factors:
    //   Side 1 (bottom, L=4, eps=0.4), Side 2 (vertical, L=3, eps=0.6), Side 3 (hypotenuse, L=5, eps=0.8).
    let vf_cav = ViewFactors {
        n: 3,
        area: vec![4.0, 3.0, 5.0],
        f: vec![
            0.0, 0.25, 0.75,
            1.0 / 3.0, 0.0, 2.0 / 3.0,
            0.6, 0.4, 0.0,
        ],
        f_env: vec![0.0; 3],
        rays: 0,
    };
    let enc_cav = Enclosure::new(&vf_cav, &[0.4, 0.6, 0.8]).unwrap();
    // 1-m copper wall (k = 400 W/(m*K)) shifts inner wall 1 by q1*L/k = (11000/4)/400 = 6.875 K
    let t1_inner = 300.0 + (11000.0 / 4.0) / 400.0;
    let q_in = [0.0, 2000.0 * 3.0, 1000.0 * 5.0];
    let (t_inner, q_rad, _) = enc_cav
        .solve_nodal(&[t1_inner, 640.0, 600.0], &[0.0; 3], 0.0, &q_in, &[Some(t1_inner), None, None], 300.0)
        .unwrap();
    // Outer wall temperatures include 1D conduction through the 1-m copper slabs (q_i * 1.0 / 400)
    let t2_outer = t_inner[1] + 2000.0 / 400.0;
    let t3_outer = t_inner[2] + 1000.0 / 400.0;
    let cav = &cs.comsol_cavity_radiation;
    println!(
        "COMSOL heat.cavity_radiation: Q1={:.1} W/m (COMSOL {:.1}, target {:.1}), \
         T2={t2_outer:.2} K (COMSOL {:.3} K, target {:.1} K), \
         T3={t3_outer:.2} K (COMSOL {:.3} K, target {:.1} K)",
        q_rad[0], cav.solver_q1_w_m, cav.target_q1_w_m,
        cav.solver_t2_k, cav.target_t2_k,
        cav.solver_t3_k, cav.target_t3_k,
    );
    assert!(rel(q_rad[0], cav.solver_q1_w_m) < 1.0e-3);
    assert!(rel(q_rad[0], cav.target_q1_w_m) < 1.0e-3);
    assert!(rel(t2_outer, cav.solver_t2_k) < 0.01);
    assert!(rel(t3_outer, cav.solver_t3_k) < 0.01);
    // Stored COMSOL 6.2 solution: normal conductive flux integral over side 1 (-10999.6369 W/m) and the
    // mean outer-wall temperatures of sides 2 and 3 (645.0755 K, 601.2419 K). Same tolerances as the
    // printed values: 0.1% on the flux (exact view factors, algebraic radiosity solve) and 1% on the
    // temperatures (the 1-m copper wall is treated as 1D conduction; COMSOL resolves it in 2D).
    let st_cav = &cav.comsol62_stored_solution;
    assert!(
        rel(q_rad[0], st_cav.q1_normal_flux_line_integral_w_m) < 1.0e-3,
        "cavity Q1: {} W/m vs stored COMSOL 6.2 {} W/m",
        q_rad[0],
        st_cav.q1_normal_flux_line_integral_w_m
    );
    assert!(
        rel(t2_outer, st_cav.t2_line_integral_over_3_m_k) < 0.01,
        "cavity T2: {t2_outer} K vs stored COMSOL 6.2 {} K",
        st_cav.t2_line_integral_over_3_m_k
    );
    assert!(
        rel(t3_outer, st_cav.t3_line_integral_over_5_m_k) < 0.01,
        "cavity T3: {t3_outer} K vs stored COMSOL 6.2 {} K",
        st_cav.t3_line_integral_over_5_m_k
    );

    // --- 7. Ansys MAPDL VM147 (gray-body radiation in conical frustum, Siegel & Howell 1981) ---
    // Heated base r1 = 0.075 m (eps1 = 0.6, q1 = 6000 W/m^2), top r3 = 0.050 m (eps3 = 0.5, T3 = 550 K),
    // height h = 0.075 m, insulated reradiating side wall 2 (eps2 = 0.8).
    let (r1, r3, h) = (0.075_f64, 0.050_f64, 0.075_f64);
    let a1 = PI * r1 * r1;
    let a3 = PI * r3 * r3;
    let a2 = PI * (r1 + r3) * (r1 - r3).hypot(h);
    let (rr1, rr3) = (r1 / h, r3 / h);
    let x_vf = 1.0 + (1.0 + rr3 * rr3) / (rr1 * rr1);
    let f13 = 0.5 * (x_vf - (x_vf * x_vf - 4.0 * (rr3 / rr1).powi(2)).sqrt());
    let f12 = 1.0 - f13;
    let f31 = (a1 / a3) * f13;
    let f32 = 1.0 - f31;
    let f21 = (a1 / a2) * f12;
    let f23 = (a3 / a2) * f32;
    let f22 = 1.0 - f21 - f23;
    let vf_cone = ViewFactors {
        n: 3,
        area: vec![a1, a2, a3],
        f: vec![0.0, f12, f13, f21, f22, f23, f31, f32, 0.0],
        f_env: vec![0.0; 3],
        rays: 0,
    };
    let enc_cone = Enclosure::new(&vf_cone, &[0.6, 0.8, 0.5]).unwrap();
    let (t_cone, _, _) = enc_cone
        .solve_nodal(&[900.0, 750.0, 550.0], &[0.0; 3], 0.0, &[6000.0 * a1, 0.0, 0.0], &[None, None, Some(550.0)], 300.0)
        .unwrap();
    let vm147 = &cs.mapdl_vm147_cone_radiation;
    println!(
        "MAPDL VM147 cone radiation: T1={:.2} K (agrees with MAPDL {:.1} K within {:.3}%, target {:.1} K within {:.3}%)",
        t_cone[0],
        vm147.solver_t1_k,
        100.0 * rel(t_cone[0], vm147.solver_t1_k),
        vm147.target_t1_k,
        100.0 * rel(t_cone[0], vm147.target_t1_k),
    );
    assert!(rel(t_cone[0], vm147.solver_t1_k) < 5.0e-3);
    assert!(rel(t_cone[0], vm147.target_t1_k) < 5.0e-3);

    // --- 8. Ansys MAPDL VM192 (radiation cooling of 2x2x4 ft carbon steel billet for 3.7 hr) ---
    // Convert Imperial inputs to SI: 1 ft = 0.3048 m, 1 lb = 0.45359237 kg, 1 Btu/(lb*R) = 4186.8 J/(kg*K), T[K] = T[R]*5/9
    let ft = 0.3048_f64;
    let vol_m3 = 2.0 * 2.0 * 4.0 * ft.powi(3);
    let area_m2 = 2.0 * (2.0 * 2.0 + 2.0 * 4.0 + 2.0 * 4.0) * ft * ft;
    let rho_si = 487.5 * 0.45359237 / ft.powi(3);
    let cp_si = 0.11 * 4186.8;
    let c_th = rho_si * cp_si * vol_m3;
    let t0_k = 2000.0 * 5.0 / 9.0;
    let tenv_k = 530.0 * 5.0 / 9.0;
    let vm192 = &cs.mapdl_vm192_billet_cooling;
    let t_end = vm192.time_hr * 3600.0;

    let run_vm192 = |dt: f64| -> f64 {
        let mut b = B::new("VM192 billet cooling", "");
        let m = b.add("th_mass", "Billet", 0.0, 0.0, &[("c", n(c_th)), ("T0", n(t0_k))]);
        let rd = b.add(
            "th_radiation",
            "Rad",
            200.0,
            0.0,
            &[("emissivity", n(1.0)), ("view", n(1.0)), ("area", n(area_m2)), ("Tenv", f(FnSpec::Const { v: tenv_k }))],
        );
        b.con(rd, "surface", m, "node");
        let mut prj = b.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.substeps.mode = SteppingMode::Fixed;
        prj.study.gravity = [0.0; 3];
        prj.study.t_end = t_end;
        prj.study.dt = dt;
        prj.study.out_dt = dt;
        let r = run(&prj, 0);
        last(&r, "Billet", "temperature") * 9.0 / 5.0 // convert K -> degR
    };
    let tb_c = run_vm192(60.0);
    let tb_f = run_vm192(15.0);
    println!(
        "MAPDL VM192 billet cooling (3.7 hr): coarse={tb_c:.2} R fine={tb_f:.2} R \
         (agrees with MAPDL {:.1} R within {:.3}%, Siegel-Howell target {:.1} R within {:.3}%)",
        vm192.solver_tb_rankine,
        100.0 * rel(tb_f, vm192.solver_tb_rankine),
        vm192.target_tb_rankine,
        100.0 * rel(tb_f, vm192.target_tb_rankine),
    );
    assert!(rel(tb_f, vm192.solver_tb_rankine) < 5.0e-3);
    assert!(rel(tb_f, vm192.target_tb_rankine) < 0.012);
    assert!((tb_f - tb_c).abs() < 2.5);
}

#[test]
fn mapdl_vm104_freezing_slab_and_fluent_vmfl050_vmfl059() {
    let data = load_dataset();
    let cs = &data.cases;

    // --- 9. Ansys MAPDL VM104 (freezing liquid slab, Dantzig 1989) ---
    // rho = 1000, cp = 4200, k = 0.60, Lf = 42000 J/kg, a = 0.01 m, T0 = 0 C, Ts = -5 C.
    let run_vm104 = |ncells: i64, dt: f64| -> f64 {
        let mut b = B::new("VM104 freezing slab", "");
        let wall = b.add("th_temperature", "ColdFace", 0.0, 0.0, &[("T", f(FnSpec::Const { v: 268.15 }))]);
        let slab = b.add(
            "th_pcm_slab",
            "Slab",
            250.0,
            0.0,
            &[
                ("area", n(1.0)),
                ("thickness", n(0.01)),
                ("n", i(ncells)),
                ("rho", n(1000.0)),
                ("t_melt", n(273.15)),
                ("dt_mushy", n(0.2)),
                ("latent", n(42000.0)),
                ("cp_s", n(4200.0)),
                ("cp_l", n(4200.0)),
                ("k_s", n(0.60)),
                ("k_l", n(0.60)),
                ("T0", n(273.25)),
            ],
        );
        b.con(wall, "node", slab, "a");
        let mut prj = b.p;
        prj.study.kind = StudyKind::Transient;
        prj.study.substeps.mode = SteppingMode::Fixed;
        prj.study.gravity = [0.0; 3];
        prj.study.t_end = 900.0;
        prj.study.dt = dt;
        prj.study.out_dt = dt;
        let r = run(&prj, 0);
        let phi = channel(&r, "Slab", "liquid fraction");
        // Complete solidification time: first sample where liquid fraction falls below 1%
        let idx = phi.iter().position(|&v| v <= 0.01).expect("slab must freeze before 900 s");
        r.time[idx]
    };
    let tf_c = run_vm104(40, 4.0);
    let tf_f = run_vm104(80, 2.0);
    let vm104 = &cs.mapdl_vm104_freezing_slab;
    let tf_mapdl_mid = 0.5 * (vm104.solver_tf_min_s + vm104.solver_tf_max_s);
    println!(
        "MAPDL VM104 freezing slab: coarse tf={tf_c:.1} s fine tf={tf_f:.1} s \
         (agrees with Dantzig target {:.1} s within {:.2}%, agrees with MAPDL {:.0}-{:.0} s within {:.2}%)",
        vm104.target_tf_s,
        100.0 * rel(tf_f, vm104.target_tf_s),
        vm104.solver_tf_min_s,
        vm104.solver_tf_max_s,
        100.0 * rel(tf_f, tf_mapdl_mid),
    );
    // Tolerance: 4% against Dantzig analytic 810 s and MAPDL 787-797 s (finite mushy zone 0.2 K + 1% threshold)
    assert!(rel(tf_f, vm104.target_tf_s) < 0.04, "VM104 tf={tf_f:.1} s vs target {:.1} s", vm104.target_tf_s);
    assert!(rel(tf_f, tf_mapdl_mid) < 0.04, "VM104 tf={tf_f:.1} s vs MAPDL {:.1} s", tf_mapdl_mid);
    assert!((tf_f - tf_c).abs() < 25.0);

    // --- 10. Ansys Fluent VMFL050 (transient semi-infinite copper slab under q = 3e5 W/m^2, t = 120 s) ---
    let run_vmfl050 = |nx: usize, dt: f64| -> (f64, f64) {
        let m = SimplexMesh::rectangle(0.0, 0.0, 0.75, 0.1, nx, 2).unwrap();
        let sp = Space::new(&m, SpaceKind::P2);
        let mut pde = ScalarPde::<f64>::poisson(Coef::constant(401.0), Coef::zero())
            .with_bc(0, Bc::Neumann(Coef::constant(3.0e5)));
        pde.da = Coef::constant(8995.67 * 381.0);
        let u0 = vec![293.0; sp.ndof];
        let u_end = transient_bdf2(&m, &sp, &pde, &u0, 0.0, 120.0, dt, true, &mut |_, _| true).unwrap();
        (
            point_value(&m, &sp, &u_end, [0.0, 0.05, 0.0]).unwrap(),
            point_value(&m, &sp, &u_end, [0.15, 0.05, 0.0]).unwrap(),
        )
    };
    let (w50_c, x50_c) = run_vmfl050(25, 2.0);
    let (w50_f, x50_f) = run_vmfl050(50, 1.0);
    let vmfl50 = &cs.fluent_vmfl050_semi_infinite_slab;
    println!(
        "Fluent VMFL050 semi-infinite slab: wall coarse={w50_c:.3} fine={w50_f:.3} K \
         (agrees with Fluent {:.2} K within {:.3}%, target {:.1} K within {:.3}%); \
         150mm coarse={x50_c:.3} fine={x50_f:.3} K (Fluent {:.2} K, target {:.1} K)",
        vmfl50.solver_wall_k,
        100.0 * rel(w50_f, vmfl50.solver_wall_k),
        vmfl50.target_wall_k,
        100.0 * rel(w50_f, vmfl50.target_wall_k),
        vmfl50.solver_150mm_k,
        vmfl50.target_150mm_k,
    );
    assert!(rel(w50_f, vmfl50.solver_wall_k) < 2.0e-3);
    assert!(rel(w50_f, vmfl50.target_wall_k) < 2.0e-3);
    assert!(rel(x50_f, vmfl50.solver_150mm_k) < 2.0e-3);
    assert!(rel(x50_f, vmfl50.target_150mm_k) < 2.0e-3);
    assert!((w50_f - w50_c).abs() < 0.2 && (x50_f - x50_c).abs() < 0.1);

    // --- 11. Ansys Fluent VMFL059 (composite solid block with internal heat generation) ---
    // Slab 1 (x in [0, 0.05]): k1 = 75, qdot = 1.5e6 W/m^3; Slab 2 (x in [0.05, 0.07]): k2 = 150, qdot = 0;
    // Left wall adiabatic, right wall (x = 0.07) Robin h = 1000 W/(m^2*K), T_inf = 303 K.
    let run_vmfl059 = |nx: usize| -> (f64, f64) {
        let m = SimplexMesh::rectangle(0.0, 0.0, 0.07, 0.02, nx, 2).unwrap();
        let sp = Space::new(&m, SpaceKind::P2);
        let pde = ScalarPde::<f64>::poisson(
            Coef::field(|a: &At| if a.x[0] < 0.05 { 75.0 } else { 150.0 }),
            Coef::field(|a: &At| if a.x[0] < 0.05 { 1.5e6 } else { 0.0 }),
        )
        .with_bc(1, Bc::Robin { q: Coef::constant(1000.0), u_inf: Coef::constant(303.0) });
        let u = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap().solve().unwrap();
        (
            point_value(&m, &sp, &u, [0.07, 0.01, 0.0]).unwrap(),
            point_value(&m, &sp, &u, [0.0, 0.01, 0.0]).unwrap(),
        )
    };
    let (cool_c, adia_c) = run_vmfl059(14);
    let (cool_f, adia_f) = run_vmfl059(28);
    let vmfl59 = &cs.fluent_vmfl059_composite_block;
    println!(
        "Fluent VMFL059 composite block: cooled coarse={cool_c:.3} fine={cool_f:.3} K \
         (agrees with Fluent {:.2} K within {:.3}%, target {:.1} K); \
         adiabatic coarse={adia_c:.3} fine={adia_f:.3} K (Fluent {:.2} K, target {:.1} K)",
        vmfl59.solver_cooled_k,
        100.0 * rel(cool_f, vmfl59.solver_cooled_k),
        vmfl59.target_cooled_k,
        vmfl59.solver_adiabatic_k,
        vmfl59.target_adiabatic_k,
    );
    assert!(rel(cool_f, vmfl59.solver_cooled_k) < 1.0e-3);
    assert!(rel(cool_f, vmfl59.target_cooled_k) < 1.0e-3);
    assert!(rel(adia_f, vmfl59.solver_adiabatic_k) < 1.0e-3);
    assert!(rel(adia_f, vmfl59.target_adiabatic_k) < 1.0e-3);
    assert!((cool_f - cool_c).abs() < 1e-6 && (adia_f - adia_c).abs() < 1e-6);
}
