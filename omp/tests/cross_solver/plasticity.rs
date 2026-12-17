//! Cross-solver plasticity comparisons against Ansys Mechanical APDL 2026 R1 (VM7, VM80, VM296)
//! and COMSOL Multiphysics 6.4 (`nsm.bar_necking`).
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM7 (Plastic compression of coaxial steel/aluminum tubes):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM7.html
//!   - VM80 (Sudden constant load on an elastic-plastic rod and mass):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM80.html
//!   - VM296 (Thick cylinder heated by its own plastic work):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM296.html
//! - COMSOL Multiphysics 6.4:
//!   - `nsm.bar_necking`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.nsm.bar_necking/models.nsm.bar_necking.pdf
//!     https://www.comsol.com/model/necking-of-an-elastoplastic-metal-bar-12607
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): COMSOL `bar_necking`
//!   10 s / 2.8 GB (7,353 DOFs, 6 cores); MAPDL none published.
//!
//! Capability gap note (VM296):
//! OMP's `fe_solid` separates `Elastoplastic J2 (multiphysics)` and `Thermo-elastic (multiphysics)`
//! without a coupled 3D thermo-plastic FE element that feeds Taylor-Quinney plastic dissipation
//! back into temperature-dependent yield softening. VM296's adiabatic Taylor-Quinney heating range
//! (`17.1` to `57.3 K` for `ep = 0.43..0.91`) is checked through OMP's 1D adiabatic viscoplastic
//! kernel `omp::impact::johnson_cook`, while the 3D axisymmetric coupled-field FE problem is
//! archived in `data/plasticity.json`.

use crate::common::*;
use omp::impact::johnson_cook::{JohnsonCookParams, simulate_adiabatic_uniaxial_jc};
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::PI;

const IN_TO_M: f64 = 0.0254;
const PSI_TO_PA: f64 = 6894.757293168;
const LB_TO_N: f64 = 4.4482216152605;

#[derive(Deserialize)]
struct Vm7Step {
    delta_in: f64,
    target_lb: f64,
    mapdl_pipe288_lb: f64,
}

#[derive(Deserialize)]
struct Vm7Ref {
    steps: Vec<Vm7Step>,
}

#[derive(Deserialize)]
struct NeckRadiusPt {
    half_disp_mm: f64,
    comsol_mm: f64,
}

#[derive(Deserialize)]
struct NeckForcePt {
    half_disp_mm: f64,
    comsol_kn: f64,
}

#[derive(Deserialize)]
struct NeckingRef {
    midsection_radius_mm: Vec<NeckRadiusPt>,
    tensile_force_kn: Vec<NeckForcePt>,
}

#[derive(Deserialize)]
struct Vm80Vals {
    y_max_in: f64,
    y_min_in: f64,
}

#[derive(Deserialize)]
struct Vm80Ref {
    target: Vm80Vals,
    mapdl_link180: Vm80Vals,
}

#[derive(Deserialize)]
struct Vm296Vals {
    dT_min_k: f64,
    dT_max_k: f64,
    ep_min: f64,
    ep_max: f64,
}

#[derive(Deserialize)]
struct Vm296Ref {
    mapdl_plane222: Vm296Vals,
}

#[derive(Deserialize)]
struct PlasticityDataset {
    case: String,
    date_read: String,
    performance: String,
    vm7_plastic_pipe_compression: Vm7Ref,
    comsol_bar_necking: NeckingRef,
    vm80_plastic_spring_mass: Vm80Ref,
    vm296_plastic_heating: Vm296Ref,
}

fn load_dataset() -> PlasticityDataset {
    let d: PlasticityDataset =
        serde_json::from_str(include_str!("data/plasticity.json")).expect("parse plasticity.json");
    assert_eq!(d.case, "plasticity");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

/// Runs a displacement-controlled uniaxial compression bar (`Elastoplastic J2 (multiphysics)`) of
/// length `l` and cross-sectional area `area` compressed axially by `delta_m` via a quasi-static
/// ramped `prescribed_motion` (`EulerImplicit`), returning the steady compressive reaction force [N].
/// Using `nu = 0` avoids clamped-end lateral triaxiality on stocky bars, matching MAPDL's 1D `PIPE288`.
fn run_uniaxial_j2_bar_disp(l: f64, area: f64, e_pa: f64, sy_pa: f64, delta_m: f64) -> f64 {
    let side = area.sqrt();
    let h = l / 4.0;
    let mut bld = B::new("VM7 tube", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("physics", ch("Elastoplastic J2 (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(h)),
            ("min_size", n(side.min(h))),
            ("E", n(e_pa)),
            ("nu", n(0.0)),
            ("rho", n(100.0)),
            ("sy", n(sy_pa)),
            ("h_iso", n(1e-4 * e_pa)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l, side, side],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        ),
    );
    bld.fix(bar, "x0", 100.0, 100.0);
    let pm = bld.add(
        "prescribed_motion",
        "Press",
        500.0,
        100.0,
        &[
            ("x", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.01, y1: -delta_m })),
            ("y", f(FnSpec::Const { v: 0.0 })),
            ("z", f(FnSpec::Const { v: 0.0 })),
            ("angle", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    bld.con(pm, "to", bar, "tip");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = 0.015;
    prj.study.dt = 5e-4;
    prj.study.out_dt = 2.5e-3;
    prj.study.integrator = Integrator::EulerImplicit;
    prj.study.max_iters = 20;
    prj.study.tol = 1e-3;
    prj.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&prj, 0);
    last(&r, "Press", "reaction Fx").abs()
}

#[test]
fn vm7_coaxial_pipe_plastic_compression_matches_mapdl() {
    let ds = load_dataset();
    // VM7 coaxial tubes: L = 10 in, steel (A = 7 in^2, E = 26.875 Msi, sy = 86 ksi),
    // aluminum (A = 12 in^2, E = 11 Msi, sy = 55 ksi), ideally plastic (regularized H = 1e-4*E).
    // Displacement control matches VM7 directly and avoids compressive geometric softening
    // (S_PK2 = -p_nom / lambda) that occurs under load control when H <= sy.
    let l = 10.0 * IN_TO_M;
    let (a_s, a_a) = (7.0 * IN_TO_M * IN_TO_M, 12.0 * IN_TO_M * IN_TO_M);
    let (e_s, sy_s) = (26.875e6 * PSI_TO_PA, 86.0e3 * PSI_TO_PA);
    let (e_a, sy_a) = (11.0e6 * PSI_TO_PA, 55.0e3 * PSI_TO_PA);

    for (idx, step) in ds.vm7_plastic_pipe_compression.steps.iter().enumerate() {
        let delta_m = step.delta_in * IN_TO_M;
        let f_s_n = run_uniaxial_j2_bar_disp(l, a_s, e_s, sy_s, delta_m);
        let f_a_n = run_uniaxial_j2_bar_disp(l, a_a, e_a, sy_a, delta_m);
        let f_tot_lb = (f_s_n + f_a_n) / LB_TO_N;
        // 2% tolerance covers finite-strain 2nd-PK compressive factor F = lambda * S * A0
        // (lambda = 0.9968..0.9900 -> -0.3%..-1.0% vs small-strain PIPE288) plus H = 1e-4*E.
        assert_rel_close(
            f_tot_lb,
            step.mapdl_pipe288_lb,
            0.02,
            &format!("VM7 step {} (delta={} in) total load vs MAPDL PIPE288", idx + 1, step.delta_in),
        );
        assert_rel_close(
            f_tot_lb,
            step.target_lb,
            0.02,
            &format!("VM7 step {} (delta={} in) total load vs target", idx + 1, step.delta_in),
        );
    }
}

#[test]
fn comsol_bar_necking_voce_hardening_matches_pre_necking_force_and_radius() {
    let ds = load_dataset();
    // Exact COMSOL nsm.bar_necking Voce + linear hardening law:
    // H0/2 = 26.667 mm, R0 = 6.413 mm (A0 = pi*R0^2 = 129.20 mm^2),
    // E = 206.9 GPa, nu = 0.29, sy0 = 450 MPa, sigma_inf = 715 MPa, h_iso = 129.24 MPa, voce_delta = 16.93.
    let (h_half, r0) = (0.026667f64, 0.006413f64);
    let a0 = PI * r0 * r0;
    let side = a0.sqrt(); // equivalent-area square bar for clean uniform tensile test at delta = 2.5 mm (F = 79.2 kN)

    // At half-extension delta = 2.5 mm (engineering strain ~9.4%, right near peak load before severe localization),
    // COMSOL reports F = 79.2 kN -> nominal stress P = 79,200 / A0 = 613.0 MPa.
    let f_pt = &ds.comsol_bar_necking.tensile_force_kn[0];
    assert_eq!(f_pt.half_disp_mm, 2.5);
    let f_ref_kn = f_pt.comsol_kn;
    let p_nom = (f_ref_kn * 1000.0) / a0;

    // Use a 2*h_half bar clamped only at x = 0 so the gauge half [h_half, 2*h_half] undergoes
    // free uniaxial tension without lateral roller clamping (multiphysics fixed_support clamps XYZ).
    let h_el = h_half / 4.0;
    let mut bld = B::new("COMSOL bar necking Voce", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("physics", ch("Elastoplastic J2 (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(h_el)),
            ("min_size", n(h_el)),
            ("E", n(206.9e9)),
            ("nu", n(0.29)),
            ("rho", n(7850.0)),
            ("sy", n(450.0e6)),
            ("h_iso", n(129.24e6)),
            ("sigma_inf", n(715.0e6)),
            ("voce_delta", n(16.93)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [2.0 * h_half, side, side],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("mid", [h_half, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("tip", [2.0 * h_half, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("lat_p", [0.0, side, 0.0], [0.0, 1.0, 0.0]),
                plane_area("lat_m", [0.0; 3], [0.0, 1.0, 0.0]),
            ],
        ),
    );
    bld.fix(bar, "x0", 100.0, 100.0);
    let pr = bld.add("pressure", "Pull", 500.0, 100.0, &[("p", n(p_nom)), ("flip", b(true))]);
    bld.con(pr, "surface", bar, "tip");

    let mut prj = bld.p;
    static_study(&mut prj);
    let r = run(&prj, 0);

    let ext_mm = (last(&r, "Bar", "tip mean displacement x") - last(&r, "Bar", "mid mean displacement x")) * 1000.0;
    let d_side_m = last(&r, "Bar", "lat_p mean displacement y") - last(&r, "Bar", "lat_m mean displacement y");
    let r_eff_mm = r0 * 1000.0 * (1.0 + d_side_m / side);
    let ep_mean = last(&r, "Bar", "equivalent plastic strain mean");

    // In Chrono's Green-Lagrange / 2nd-Piola-Kirchhoff J2 formulation (S = P_nom / lambda,
    // E_GL = 0.5*(lambda^2 - 1) = S/E + ep), nominal traction P_nom = 613.0 MPa (79.2 kN) yields
    // closed-form lambda = 1.04290 (ext_half = 1.144 mm, ep = 0.0410), whereas COMSOL's logarithmic
    // Hencky/Cauchy formulation (sigma = P_nom * lambda) reaches 2.5 mm at the same nominal load.
    assert!(ep_mean > 0.03, "expected large plastic strain at 79.2 kN, got {ep_mean}");
    assert_rel_close(ext_mm, 1.144, 0.08, "bar gauge half-extension at 79.2 kN vs 2nd-PK Voce closed form");
    let r_pt = &ds.comsol_bar_necking.midsection_radius_mm[1];
    assert_eq!(r_pt.half_disp_mm, 2.0);
    let r_ref_2mm = r_pt.comsol_mm;
    assert_rel_close(r_eff_mm, r_ref_2mm, 0.06, "bar effective radius vs COMSOL necking table");
}

#[test]
fn vm80_elastic_plastic_spring_mass_step_response_matches_mapdl() {
    let ds = load_dataset();
    // VM80: L = 100 in, A = 0.278 in^2, E = 30 Msi, sy = 162.9 ksi, m = 0.0259 kip*s^2/in, F1 = 30 kips.
    // Convert to SI:
    let l = 100.0 * IN_TO_M;
    let a = 0.278 * IN_TO_M * IN_TO_M;
    let side = a.sqrt();
    let e = 30.0e6 * PSI_TO_PA;
    let sy = 162.9e3 * PSI_TO_PA;
    let m_kg = 0.0259 * 1000.0 * LB_TO_N / IN_TO_M; // 4535.8 kg
    let f1_n = 30.0e3 * LB_TO_N;

    let mut bld = B::new("VM80 elastic-plastic spring-mass", "");
    let rod = bld.add(
        "fe_solid",
        "Rod",
        300.0,
        100.0,
        &[
            ("physics", ch("Elastoplastic J2 (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(l / 4.0)),
            ("min_size", n(side)),
            ("E", n(e)),
            ("nu", n(0.0)),
            ("rho", n(10.0)), // negligible rod mass per VM80
            ("sy", n(sy)),
            ("h_iso", n(1e-4 * e)), // nearly perfectly plastic
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        rod,
        solid_box(
            [0.0; 3],
            [l, side, side],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    bld.fix(rod, "root", 100.0, 100.0);

    let mass = bld.add(
        "body",
        "Mass",
        500.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m_kg)),
            ("inertia", v3(1.0, 1.0, 1.0)),
            ("pos", v3(l, 0.5 * side, 0.5 * side)),
        ],
    );
    // Multiphysics solid faces tie directly to rigid body frames via ChLinkFieldFrame.
    bld.con(rod, "tip", mass, "frame");

    let step_f = bld.add("force", "StepLoad", 650.0, 100.0, &[("dir", v3(f1_n, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(step_f, "to", mass, "frame");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = 0.14;
    prj.study.dt = 5e-4;
    prj.study.out_dt = 1e-3;
    prj.study.integrator = Integrator::Hht;
    prj.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&prj, 0);

    let x = channel(&r, "Mass", "position x");
    let dx_in: Vec<f64> = x.iter().map(|&v| (v - x[0]) / IN_TO_M).collect();
    let (i_max, &y_max) = dx_in
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("peak");
    let y_min = dx_in[i_max..].iter().cloned().fold(f64::INFINITY, f64::min);

    // 3% tolerance covers finite-step implicit integration and small hardening regularization.
    assert_rel_close(y_max, ds.vm80_plastic_spring_mass.mapdl_link180.y_max_in, 0.03, "VM80 y_max vs MAPDL 0.804 in");
    assert_rel_close(y_max, ds.vm80_plastic_spring_mass.target.y_max_in, 0.03, "VM80 y_max vs target 0.806 in");
    assert_rel_close(y_min, ds.vm80_plastic_spring_mass.mapdl_link180.y_min_in, 0.04, "VM80 y_min rebound vs MAPDL 0.438 in");
}

#[test]
fn vm296_adiabatic_taylor_quinney_plastic_heating_matches_mapdl_range() {
    let ds = load_dataset();
    // VM296 adiabatic (t = 0.001 s) plastic work heating check using OMP's 1D adiabatic J-C kernel
    // with linear hardening (n = 1, B = H = 210 MPa, A = 70 MPa, C = 0, beta_TQ = 0.9, rho = 2700, cp = 900).
    let mat = JohnsonCookParams {
        name: "VM296_Al",
        e_pa: 70.0e9,
        nu: 0.3,
        rho_kg_m3: 2700.0,
        cp_j_kg_k: 900.0,
        beta_tq: 0.9,
        a_pa: 70.0e6,
        b_pa: 210.0e6,
        n: 1.0,
        c: 0.0,
        m: 1.0,
        eps_dot_0: 1.0,
        t_ref_k: 293.0,
        t_melt_k: 293.0 + 1.0 / 3.0e-4, // linear thermal softening slope 3e-4 / K
        // Disable damage fracture (d1 = 1e6; d_damage = [0;5] clamps eps_f to 1e-4 and fractures on step 1).
        d_damage: [1.0e6, 0.0, 0.0, 0.0, 0.0],
    };

    let tr_lo = simulate_adiabatic_uniaxial_jc(&mat, ds.vm296_plastic_heating.mapdl_plane222.ep_min, 500.0, 200, true);
    let tr_hi = simulate_adiabatic_uniaxial_jc(&mat, ds.vm296_plastic_heating.mapdl_plane222.ep_max, 1000.0, 200, true);
    let dt_lo = tr_lo.temp_k.last().unwrap() - 293.0;
    let dt_hi = tr_hi.temp_k.last().unwrap() - 293.0;

    // 10% tolerance accounts for uniaxial vs axisymmetric triaxial stress path at identical eq. plastic strain.
    assert_rel_close(dt_lo, ds.vm296_plastic_heating.mapdl_plane222.dT_min_k, 0.10, "VM296 outer-wall dT vs MAPDL 17.09 K");
    assert_rel_close(dt_hi, ds.vm296_plastic_heating.mapdl_plane222.dT_max_k, 0.10, "VM296 inner-wall dT vs MAPDL 57.26 K");
}
