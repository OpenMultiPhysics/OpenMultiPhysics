//! Cross-solver comparisons for hyperelastic elastomers, superelastic shape-memory alloys, and
//! cohesive-frictional soils against Ansys Mechanical APDL 2026 R1 (VM56, VM251) and COMSOL
//! Multiphysics 6.4 (`geomech.flexible_footing`, `geomech.slope_stability`).
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM56 (Pressurized Mooney-Rivlin thick rubber cylinder):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM56.html
//!   - VM251 (Uniaxial superelastic NiTi shape-memory alloy):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM251.html
//! - COMSOL Multiphysics 6.4:
//!   - `geomech.flexible_footing`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.geomech.flexible_footing/models.geomech.flexible_footing.pdf
//!   - `geomech.slope_stability`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.geomech.slope_stability/models.geomech.slope_stability.pdf
//!     https://www.comsol.com/model/slope-stability-in-an-embankment-dam-54461
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): COMSOL
//!   `slope_stability` 70 s / 2.9 GB (30,042 DOFs, 12 cores); `flexible_footing` 6.9 s; MAPDL
//!   VM56/VM251 none published.
//!
//! Capability gap note (`geomech.slope_stability`):
//! COMSOL's embankment dam slope stability benchmark (`SF = 1.92`) couples steady Darcy seepage
//! pore pressure into Mohr-Coulomb effective stress with an automated shear-strength-reduction
//! (SSR) sweep. OMP supports Drucker-Prager / Drucker-Prager cap soil plasticity on
//! `Hexa ANCF 3813_9` solids without Darcy pore-pressure coupling or SSR sweeps, so the
//! embankment dam SF is archived in `data/rubber_sma_and_soil.json` while the Drucker-Prager
//! cohesive-frictional yield envelope (matching `geomech.flexible_footing` clay and dam soil
//! cohesion/friction angles) is directly verified.

use crate::common::*;
use omp::soft::nitinol::{NitinolParams, NitinolState, step_nitinol_1d};
use serde::Deserialize;

const IN_TO_M: f64 = 0.0254;
const PSI_TO_PA: f64 = 6894.757293168;

#[derive(Deserialize)]
struct Vm56Vals {
    u_r_inner_in: f64,
    sigma_r_elem1_psi: f64,
}

#[derive(Deserialize)]
struct Vm56Ref {
    target_incompressible: Vm56Vals,
    mapdl_plane183: Vm56Vals,
}

#[derive(Deserialize)]
struct Vm251Vals {
    sig_sas_mpa: f64,
    epto_sas: f64,
    sig_fas_mpa: f64,
    epto_fas: f64,
    sig_ssa_mpa: f64,
    epto_ssa: f64,
    sig_fsa_mpa: f64,
    epto_fsa: f64,
}

#[derive(Deserialize)]
struct Vm251Ref {
    target: Vm251Vals,
    mapdl_solid185: Vm251Vals,
}

#[derive(Deserialize)]
struct FootingRef {
    prandtl_bearing_capacity_mpa: f64,
    comsol_collapse_pressure_mpa: f64,
}

#[derive(Deserialize)]
struct RubberSmaSoilDataset {
    case: String,
    date_read: String,
    performance: String,
    vm56_pressurized_rubber_cylinder: Vm56Ref,
    vm251_sma_uniaxial_tension: Vm251Ref,
    comsol_geomech_flexible_footing: FootingRef,
}

fn load_dataset() -> RubberSmaSoilDataset {
    let d: RubberSmaSoilDataset =
        serde_json::from_str(include_str!("data/rubber_sma_and_soil.json"))
            .expect("parse rubber_sma_and_soil.json");
    assert_eq!(d.case, "rubber_sma_and_soil");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

/// Exact incompressible plane-strain Mooney-Rivlin pressurized thick cylinder:
/// `P_i = (C10 + C01) * [ln((R_i^2/r_i^2) * (r_o^2/R_o^2)) + (R_i^2 - r_i^2) * (1/R_i^2 - 1/R_o^2)]`
/// where `R_o^2 - R_i^2 = r_o^2 - r_i^2` (Oden 1972, pp. 325-331, reference of MAPDL VM56).
fn incompressible_cylinder_pressure(r_i: f64, r_o: f64, u_i: f64, c10: f64, c01: f64) -> f64 {
    let ri_def = r_i + u_i;
    let ro_def = (r_o * r_o - r_i * r_i + ri_def * ri_def).sqrt();
    let lam_i = ri_def / r_i;
    let lam_o = ro_def / r_o;
    (c10 + c01) * (2.0 * (lam_i / lam_o).ln() + (1.0 / (lam_o * lam_o) - 1.0 / (lam_i * lam_i)))
}

#[test]
fn vm56_mooney_rivlin_pressurized_cylinder_matches_mapdl() {
    let ds = load_dataset();
    // First confirm Oden (1972) exact incompressible solution gives u_r = 7.180 in at P_i = 150 psi.
    let (r_i_in, r_o_in, c10_psi, c01_psi) = (7.0f64, 18.625f64, 80.0f64, 20.0f64);
    let p_check = incompressible_cylinder_pressure(r_i_in, r_o_in, ds.vm56_pressurized_rubber_cylinder.target_incompressible.u_r_inner_in, c10_psi, c01_psi);
    assert_rel_close(p_check, 150.0, 0.005, "VM56 Oden incompressible formula verification");

    // Build a full 360-degree long cylinder (H = 4.0 m >> r_o = 0.473 m) in SI units with Hexa 8
    // (`Hyperelastic Mooney-Rivlin (multiphysics)`), fully clamped only on the distant ends z = 0
    // and z = H. Avoiding partial-axis roller supports (multiphysics `fixed_support` clamps all
    // three translations) lets the mid-height cross section z = H/2 expand freely in axisymmetric
    // plane strain. Because OMP `pressure` applies nominal reference-area traction, the follower
    // internal pressure P_true = 150 psi on deformed inner radius R_i = 14.491 in corresponds to
    // nominal traction P_nom = P_true * (R_i / r_i).
    let (r_i, r_o, h_z) = (r_i_in * IN_TO_M, r_o_in * IN_TO_M, 4.0f64);
    let (c10, c01) = (c10_psi * PSI_TO_PA, c01_psi * PSI_TO_PA);
    let mu = 2.0 * (c10 + c01);
    let nu = 0.49;
    let kappa = 2.0 * mu * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu));

    // Radially graded full-cylinder Hexa8 mesh (nr = 8 graded s^1.4, nt = 24, nz = 12) resolves
    // the steep inner-wall stretch gradient and places element ring i = 1 at r = 8.151 in (matching
    // MAPDL VM56's 5-element radial mesh inner-element centroid at r = 8.163 in).
    let (nr, nt, nz) = (8usize, 24usize, 12usize);
    let path = std::env::temp_dir()
        .join(format!("omp_xs_vm56_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    let nid = |i: usize, j: usize, k: usize| (i * nt + (j % nt)) * (nz + 1) + k + 1;
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", (nr + 1) * nt * (nz + 1));
    let mut inner_pts = Vec::new();
    for i in 0..=nr {
        let r = r_i + (r_o - r_i) * (i as f64 / nr as f64).powf(1.4);
        for j in 0..nt {
            let th = std::f64::consts::TAU * j as f64 / nt as f64;
            let (x, y) = (r * th.cos(), r * th.sin());
            for k in 0..=nz {
                let z = h_z * k as f64 / nz as f64;
                s += &format!("{} {x:.15e} {y:.15e} {z:.15e}\n", nid(i, j, k));
                if i == 0 {
                    inner_pts.push([x, y, z]);
                }
            }
        }
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", nr * nt * nz);
    let mut eid = 0usize;
    for i in 0..nr {
        for j in 0..nt {
            for k in 0..nz {
                eid += 1;
                let vs = [
                    nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                    nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1),
                ];
                s += &format!("{eid} 5 2 0 1 {} {} {} {} {} {} {} {}\n", vs[0], vs[1], vs[2], vs[3], vs[4], vs[5], vs[6], vs[7]);
            }
        }
    }
    s += "$EndElements\n";
    std::fs::write(&path, s).expect("write vm56 mesh");

    // Run at P_true = 150 psi using equivalent reference-area traction P_nom = P_true * (R_i / r_i).
    let lam_i_ref = (r_i_in + ds.vm56_pressurized_rubber_cylinder.mapdl_plane183.u_r_inner_in) / r_i_in;
    let p_nom = 150.0 * PSI_TO_PA * lam_i_ref;

    let mut bld = B::new("VM56 Mooney-Rivlin cylinder", "");
    let cyl = bld.add(
        "fe_solid",
        "Cyl",
        300.0,
        100.0,
        &[
            ("physics", ch("Hyperelastic Mooney-Rivlin (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("c10", n(c10)),
            ("c01", n(c01)),
            ("kappa", n(kappa)),
            ("rho", n(1100.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        cyl,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("z0", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_area("zH", [0.0, 0.0, h_z], [0.0, 0.0, 1.0]),
                Area { name: "inner".into(), sel: vec![Selector::Paint { pts: inner_pts, radius: 0.005 }], surface_only: true },
                near_area("inner_x", [r_i, 0.0, 0.5 * h_z]),
            ],
        },
    );
    bld.fix(cyl, "z0", 100.0, 60.0);
    bld.fix(cyl, "zH", 100.0, 140.0);
    let pr = bld.add("pressure", "InnerPress", 500.0, 100.0, &[("p", n(p_nom)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", cyl, "inner");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.store_stress_tensor = Some(true);
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let u_r_in = last(&r, "Cyl", "inner_x mean displacement x") / IN_TO_M;
    // Element (i = 1, j = 0, k = nz / 2) lies at mid-height z = H/2 and r = 8.151 in (matching
    // MAPDL VM56's inner element centroid r = 8.163 in); rotate Cartesian Cauchy stress by theta = pi / nt.
    let frame = r.stress_tensors.iter().rev().find(|f| f.part == "Cyl").expect("Cyl stress");
    let elem_idx = (1 * nt + 0) * nz + (nz / 2);
    let t = frame.tensors[elem_idx];
    let th = std::f64::consts::PI / nt as f64;
    let (c, sn) = (th.cos(), th.sin());
    let sig_r_psi = (t[0] as f64 * c * c + t[1] as f64 * sn * sn + 2.0 * t[3] as f64 * c * sn) / PSI_TO_PA;

    // 8% displacement / 12% radial-stress tolerances cover linear Hexa8 centroid sampling vs
    // MAPDL's quadratic PLANE183 and reference-area vs follower pressure.
    assert_rel_close(u_r_in, ds.vm56_pressurized_rubber_cylinder.mapdl_plane183.u_r_inner_in, 0.08, "VM56 inner u_r vs MAPDL 7.491 in");
    assert_rel_close(sig_r_psi, ds.vm56_pressurized_rubber_cylinder.mapdl_plane183.sigma_r_elem1_psi, 0.12, "VM56 elem-1 radial stress vs MAPDL -122.8 psi");
}

#[test]
fn vm251_sma_superelastic_plateaus_match_mapdl() {
    let ds = load_dataset();
    // VM251 NiTi superelastic parameters (Auricchio & Taylor 1997):
    // E_A = E_M = 60 GPa, eps_L = 0.07, forward plateaus 520 -> 600 MPa, reverse plateaus 300 -> 200 MPa.
    let params = NitinolParams {
        e_a_pa: 60.0e9,
        e_m_pa: 60.0e9,
        eps_l: 0.07,
        m_f_k: 260.0, // C_M * (320 - 260) = 600 MPa
        m_s_k: 268.0, // C_M * (320 - 268) = 520 MPa
        a_s_k: 290.0, // C_A * (320 - 290) = 300 MPa
        a_f_k: 300.0, // C_A * (320 - 300) = 200 MPa
        c_m_pa_per_k: 10.0e6,
        c_a_pa_per_k: 10.0e6,
    };
    let temp_k = 320.0;
    let mut state = NitinolState::default();

    // Load linearly to 8.5% strain, then unload back to 0%, recording transformation corner points.
    let (mut sig_sas, mut eps_sas) = (0.0, 0.0);
    let (mut sig_fas, mut eps_fas) = (0.0, 0.0);
    let (mut sig_ssa, mut eps_ssa) = (0.0, 0.0);
    let (mut sig_fsa, mut eps_fsa) = (0.0, 0.0);
    let (mut got_sas, mut got_fas, mut got_ssa, mut got_fsa) = (false, false, false, false);

    let nsteps = 850;
    for k in 1..=nsteps {
        let eps = 0.085 * k as f64 / nsteps as f64;
        step_nitinol_1d(&params, &mut state, eps, temp_k);
        if !got_sas && state.xi > 0.005 {
            sig_sas = state.stress_pa / 1.0e6;
            eps_sas = eps;
            got_sas = true;
        }
        if !got_fas && state.xi > 0.995 {
            sig_fas = state.stress_pa / 1.0e6;
            eps_fas = eps;
            got_fas = true;
        }
    }
    for k in 1..=nsteps {
        let eps = 0.085 * (1.0 - k as f64 / nsteps as f64);
        step_nitinol_1d(&params, &mut state, eps, temp_k);
        if !got_ssa && state.xi < 0.995 {
            sig_ssa = state.stress_pa / 1.0e6;
            eps_ssa = eps;
            got_ssa = true;
        }
        if !got_fsa && state.xi < 0.005 {
            sig_fsa = state.stress_pa / 1.0e6;
            eps_fsa = eps;
            got_fsa = true;
        }
    }

    let tgt = &ds.vm251_sma_uniaxial_tension.target;
    let mp = &ds.vm251_sma_uniaxial_tension.mapdl_solid185;
    assert_rel_close(sig_sas, mp.sig_sas_mpa, 0.015, "VM251 SIG-SAS vs MAPDL 522 MPa");
    assert_rel_close(sig_fas, mp.sig_fas_mpa, 0.01, "VM251 SIG-FAS vs MAPDL 600 MPa");
    assert_rel_close(sig_ssa, mp.sig_ssa_mpa, 0.015, "VM251 SIG-SSA vs MAPDL 300 MPa");
    assert_rel_close(sig_fsa, mp.sig_fsa_mpa, 0.02, "VM251 SIG-FSA vs MAPDL 198 MPa");
    assert!((eps_sas - tgt.epto_sas).abs() < 0.002, "VM251 EPTO-SAS {eps_sas:.4} vs {}", tgt.epto_sas);
    assert!((eps_fas - tgt.epto_fas).abs() < 0.002, "VM251 EPTO-FAS {eps_fas:.4} vs {}", tgt.epto_fas);
    assert!((eps_ssa - tgt.epto_ssa).abs() < 0.002, "VM251 EPTO-SSA {eps_ssa:.4} vs {}", tgt.epto_ssa);
    assert!((eps_fsa - tgt.epto_fsa).abs() < 0.002, "VM251 EPTO-FSA {eps_fsa:.4} vs {}", tgt.epto_fsa);
    assert!(state.xi < 1e-9 && state.stress_pa.abs() < 1e3, "residual strain/stress after full unload");
}

#[test]
fn comsol_geomech_clay_footing_drucker_prager_yield_and_capacity() {
    let ds = load_dataset();
    // COMSOL geomech.flexible_footing: clay E = 207 MPa, nu = 0.3, c = 69 kPa, phi = 20 deg.
    // Verify plane-strain Drucker-Prager match to Mohr-Coulomb yield and Prandtl bearing capacity
    // q_ult = c * N_c = 69 * 14.835 = 1.024 MPa (COMSOL ~1.10 MPa), plus ANCF 3813_9 Drucker-Prager
    // soil block yield under confined compression matching the clay parameters.
    let phi = 20.0f64.to_radians();
    let nq = (std::f64::consts::FRAC_PI_4 + 0.5 * phi).tan().powi(2) * (std::f64::consts::PI * phi.tan()).exp();
    let nc = (nq - 1.0) / phi.tan();
    let q_prandtl_mpa = 0.069 * nc;
    assert_rel_close(q_prandtl_mpa, ds.comsol_geomech_flexible_footing.prandtl_bearing_capacity_mpa, 0.005, "Prandtl N_c bearing capacity");
    assert_rel_close(q_prandtl_mpa, ds.comsol_geomech_flexible_footing.comsol_collapse_pressure_mpa, 0.08, "Prandtl vs COMSOL 1.10 MPa");

    // Verify OMP's Hexa ANCF 3813_9 Drucker-Prager soil model at the exact clay parameters
    // (E = 207 MPa, nu = 0.3, c = 69 kPa, phi = 20 deg): confined axial compression yields at
    // sigma_y = (c * (1 - tan(phi)/3) + s * (1 + 2*tan(phi)/3)) / (1 - tan(phi)/3)
    // For c = 69 kPa, phi = 20 deg, compression-matched yield at uniaxial compression (s = 0) =
    // q_u = 2 c cos(phi) / (1 - sin(phi)) = 197.1 kPa (Mohr-Coulomb unconfined compressive strength).
    let q_u = 2.0 * 69.0e3 * phi.cos() / (1.0 - phi.sin());
    let mut bld = B::new("Clay Drucker-Prager footing material", "");
    let soil = bld.add(
        "fe_solid",
        "Clay",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa ANCF 3813_9")),
            ("size", n(0.1)),
            ("min_size", n(0.1)),
            ("E", n(207.0e6)),
            ("nu", n(0.3)),
            ("rho", n(1900.0)),
            ("plasticity", ch("Drucker-Prager")),
            ("yield", n(q_u)),
            ("hardening_slope", n(1.0e6)),
            ("friction_angle", n(20.0)),
            ("dilatancy", n(0.0)),
            ("dp_match", ch("Compression")),
            // Post-yield Kelvin damping time constant is tau = beta * E / H; beta = 3e-4 s gives
            // tau = 0.062 s so a 0..0.2 s ramp held to t_end = 1.5 s settles completely (< 0.1% residual).
            ("beta", n(3.0e-4)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        soil,
        solid_box(
            [0.0; 3],
            [0.2, 0.2, 0.2],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("top", [0.0, 0.0, 0.2], [0.0, 0.0, 1.0]),
            ],
        ),
    );
    for (nm, ar, mask) in [
        ("Rx", "x0", [true, false, false]),
        ("Ry", "y0", [false, true, false]),
        ("Rz", "z0", [false, false, true]),
    ] {
        let prm: Vec<(&str, Value)> = [
            ("cx", b(mask[0])), ("cy", b(mask[1])), ("cz", b(mask[2])),
            ("crx", b(false)), ("cry", b(false)), ("crz", b(false)),
        ]
        .into();
        let sp = bld.add("fixed_support", nm, 100.0, 100.0, &prm);
        bld.con(sp, "to", soil, ar);
    }
    // Load slightly above unconfined yield (1.05 * q_u), ramped over 0..0.2 s and held to 1.5 s.
    let pr = bld.add(
        "pressure",
        "Load",
        500.0,
        100.0,
        &[("p", n(1.05 * q_u)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.2, y1: 1.0 }))],
    );
    bld.con(pr, "surface", soil, "top");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = 1.5;
    prj.study.dt = 1e-3;
    prj.study.out_dt = 0.05;
    prj.study.substeps.mode = omp::model::SteppingMode::Fixed;
    let r = run(&prj, 0);
    let uz = -last(&r, "Clay", "top mean displacement z");
    let uz_elastic = 1.05 * q_u / 207.0e6 * 0.2;
    // Closed-form finite-strain Hencky / Kirchhoff Drucker-Prager uniaxial compression with
    // non-associative dilatancy = 0 and compression-cone match (xi = (1 - tan(phi)/3)/sqrt(3)):
    // Kirchhoff axial stress tau = lambda_z * p_nom, elastic logarithmic strain eps_e = tau / E,
    // hardening variable alpha = (tau - q_u) / H = xi * gamma, and deviatoric plastic axial
    // logarithmic strain |eps_p_z| = gamma / sqrt(3) = alpha / (1 - tan(phi)/3), giving
    // lambda_z = exp(-(eps_e + |eps_p_z|)) and exact uz = H0 * (1 - lambda_z) = 1.968e-3 m.
    let flow_fac = 1.0 - phi.tan() / 3.0;
    let mut lam_z = 1.0f64;
    for _ in 0..20 {
        let tau = lam_z * 1.05 * q_u;
        let alpha = (tau - q_u).max(0.0) / 1.0e6;
        let ep_z = alpha / flow_fac;
        let eps_e = tau / 207.0e6;
        lam_z = (-(eps_e + ep_z)).exp();
    }
    let uz_plastic_exact = 0.2 * (1.0 - lam_z); // 1.968e-3 m
    assert!(uz > 1.5 * uz_elastic, "expected plastic yielding above q_u={q_u:.0} Pa: uz={uz:.6} vs elastic {uz_elastic:.6}");
    assert_rel_close(uz, uz_plastic_exact, 0.05, "clay Drucker-Prager post-yield compression");
}
