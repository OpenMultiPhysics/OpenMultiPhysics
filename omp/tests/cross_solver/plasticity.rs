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
//! COMSOL `nsm.bar_necking`: the published model is displacement controlled (2D axisymmetric half bar, end face driven
//! axially and fixed radially, no imperfection) with multiplicative large-strain plasticity and an implicit-gradient
//! regularisation of the neck (l_int = 0.15 mm); its load maximum (about 79.5 kN) lies near 3 mm half-extension. The
//! 2.5 mm point of the table (79.2 kN) is therefore pre-peak uniform elongation, not a necking result. It is compared
//! with the finite-strain logarithmic option of the `fe_solid` J2 material (force and mid-section radius, displacement
//! controlled); the default small-strain option overshoots it by 20 % and a second test pins that. Post-peak table
//! points are not asserted: a local J2 model on a coarse mesh is mesh dependent there.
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

/// Published `nsm.bar_necking` bar (Voce + linear hardening, E = 206.9 GPa, nu = 0.29, sy0 = 450 MPa, sigma_inf = 715 MPa,
/// h_iso = 129.24 MPa, delta = 16.93; half length 26.667 mm, R0 = 6.413 mm) as a full bar of equal cross-section area
/// (square, side sqrt(pi R0^2)) with both end faces radially fixed: the fixed x = 0 face and the tip face, which a
/// quasi-static `prescribed_motion` ramp (`EulerImplicit`) pulls by twice the half-extension `half_ext_mm`. Returns the
/// tip reaction force [N] and the radius [mm] of the mid cross-section, `R0 (1 + u_lat / side)`, from the lateral
/// displacement of the two mid-plane edge lines (not a mean over the lateral face). `finite` selects the finite-strain
/// logarithmic option of the J2 material (kind, key and option literals on one line so that the option-coverage
/// ledger credits it); otherwise the default small-strain Green-Lagrange option runs.
#[rustfmt::skip]
fn run_necking_bar(finite: bool, half_ext_mm: f64) -> (f64, f64) {
    let (h_half, r0) = (0.026667f64, 0.006413f64);
    let side = (PI * r0 * r0).sqrt();
    let h_el = h_half / 4.0;
    let finite_opt = ("fe_solid", "strain_measure", "Finite strain (logarithmic, multiplicative)");
    let mut attrs: Vec<(&str, Value)> = vec![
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
    ];
    if finite {
        attrs.push((finite_opt.1, ch(finite_opt.2)));
    }
    let mut bld = B::new("COMSOL bar necking Voce", "");
    let bar = bld.add(finite_opt.0, "Bar", 300.0, 100.0, &attrs);
    let e = 1.0e-6;
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [2.0 * h_half, side, side],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("tip", [2.0 * h_half, 0.0, 0.0], [1.0, 0.0, 0.0]),
                box_area("mid_lat_p", [h_half - e, side - e, -e], [h_half + e, side + e, side + e]),
                box_area("mid_lat_m", [h_half - e, -e, -e], [h_half + e, e, side + e]),
            ],
        ),
    );
    bld.fix(bar, "x0", 100.0, 100.0);
    let pm = bld.add(
        "prescribed_motion",
        "Pull",
        500.0,
        100.0,
        &[
            ("x", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.01, y1: 2.0e-3 * half_ext_mm })),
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
    let force_n = last(&r, "Pull", "reaction Fx").abs();
    let d_side = last(&r, "Bar", "mid_lat_p mean displacement y") - last(&r, "Bar", "mid_lat_m mean displacement y");
    (force_n, r0 * 1.0e3 * (1.0 + d_side / side))
}

/// Pre-peak uniform elongation of the published bar (`nsm.bar_necking`) with the finite-strain logarithmic J2 option:
/// the reaction force at half-extension 2.5 mm is 79.2 kN, the mid-section radius 6.1 mm (published table, interpolated
/// between 2 mm: 6.2 and 3 mm: 6.0), and the force still rises from 2.0 mm to 2.5 mm (the load maximum of about
/// 79.5 kN lies near 3 mm). The point is not a necking result: no neck has formed at 2.5 mm, the elongation is uniform.
/// Hand values of the uniform bar with the logarithmic model: 77.24 kN at 2.0 mm, 78.64 kN at 2.5 mm (grip triaxiality
/// accounts for the rest of the 79.2 kN), 6.136 mm radius.
///
/// Post-peak points (5.0 mm and beyond) are not asserted: the published model regularises the neck with an implicit
/// gradient (nonlocal, l_int = 0.15 mm), and a local J2 model on a coarse mesh is mesh dependent after the load maximum.
/// The published model is displacement controlled (axisymmetric half model, end face driven axially and fixed
/// radially); a load-controlled run cannot resolve the point, since dF/du is only about 1.4 kN/mm at 2.5 mm.
#[test]
fn comsol_bar_necking_finite_strain_j2_pre_peak_force_and_radius() {
    let ds = load_dataset();
    let f_pt = &ds.comsol_bar_necking.tensile_force_kn[0];
    assert_eq!(f_pt.half_disp_mm, 2.5);
    let tbl = &ds.comsol_bar_necking.midsection_radius_mm;
    let (r2, r3) = (&tbl[1], &tbl[2]);
    assert_eq!((r2.half_disp_mm, r3.half_disp_mm), (2.0, 3.0));
    let r_ref_mm = 0.5 * (r2.comsol_mm + r3.comsol_mm); // 6.1 mm at 2.5 mm

    let (f_20, _) = run_necking_bar(true, 2.0);
    let (f_25, r_25) = run_necking_bar(true, 2.5);
    measure("neck_force_kn_2p5", f_25 * 1e-3, f_pt.comsol_kn);
    measure("neck_force_kn_2p0", f_20 * 1e-3, 77.24);
    measure("neck_radius_mm_2p5", r_25, r_ref_mm);
    // 0.5 %: observed -0.16 % (the published value has three figures, 0.13 %); the uniform-bar hand value is
    // 78.64 kN (-0.7 % from the published value) and the radially fixed end faces add a triaxial stress state near the
    // ends that the hand value omits (observed +0.55 % over it), so the agreement is partly fortuitous and a
    // tighter band would pin the mesh (6.7 mm elements).
    assert_rel_close(f_25 * 1e-3, f_pt.comsol_kn, 0.005, "bar reaction at half-extension 2.5 mm vs COMSOL 79.2 kN");
    // 1.5 % against the uniform-bar logarithmic-model hand values (77.24 kN at 2.0 mm, 78.64 kN at 2.5 mm): observed
    // +0.86 % and +0.55 %, from the grip triaxiality.
    assert_rel_close(f_20 * 1e-3, 77.24, 0.015, "bar reaction at half-extension 2.0 mm vs uniform-bar hand value");
    assert_rel_close(f_25 * 1e-3, 78.64, 0.015, "bar reaction at half-extension 2.5 mm vs uniform-bar hand value");
    // 1 %: the table has one decimal (half a unit is 0.8 % at 6.1 mm), observed 0.005 %; the uniform-bar hand value is
    // 6.136 mm and the undeformed radius 6.413 mm (5 % off) is rejected.
    assert_rel_close(r_25, r_ref_mm, 0.01, "bar mid-section radius at half-extension 2.5 mm vs published table");
    assert!(f_20 < f_25, "force must still rise from 2.0 mm ({:.2} kN) to 2.5 mm ({:.2} kN)", f_20 * 1e-3, f_25 * 1e-3);
}

/// The default small-strain (Green-Lagrange, additive) J2 option on the same bar: it applies the hardening law to the
/// second Piola-Kirchhoff stress and the Green-Lagrange plastic strain, so its nominal force keeps growing with the
/// stretch. Hand value, uniform bar: P = lambda S with S = sigma_y(alpha) (Voce) and alpha + S / E = (lambda^2 - 1) / 2,
/// lambda = 1 + 2.5 / 26.667, which gives about 95.3 kN (20 % above the published 79.2 kN). This pins the limit of validity
/// of the default option at 9 % elongation instead of hiding it: it asserts the difference from the published value.
#[test]
fn comsol_bar_small_strain_j2_option_overshoots_the_published_force_at_2p5_mm() {
    let (e_pa, sy0, s_inf, h_iso, delta) = (206.9e9, 450.0e6, 715.0e6, 129.24e6, 16.93);
    let a0 = PI * 0.006413f64 * 0.006413f64;
    let lam = 1.0 + 2.5 / 26.667;
    let e_gl = 0.5 * (lam * lam - 1.0);
    let sigma_y = |alpha: f64| sy0 + h_iso * alpha + (s_inf - sy0) * (1.0 - (-delta * alpha).exp());
    let (mut lo, mut hi) = (0.0f64, e_gl);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid + sigma_y(mid) / e_pa > e_gl {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let hand_kn = lam * sigma_y(0.5 * (lo + hi)) * a0 * 1e-3;

    let (f_n, _) = run_necking_bar(false, 2.5);
    let published_kn = load_dataset().comsol_bar_necking.tensile_force_kn[0].comsol_kn;
    measure("small_strain_force_kn_2p5", f_n * 1e-3, hand_kn);
    // 5 %: observed +3.1 %. The uniform-bar hand value omits the triaxial stress state the radially fixed end faces
    // impose on a bar of aspect ratio 4 (0.55 % in the finite-strain run of the same mesh), and the small-strain
    // option's Green-Lagrange lateral response under the 9 % stretch may add to it; 5 % is 1.6 x the observed deviation and still
    // far below the 20 % gap to the published value.
    assert_rel_close(f_n * 1e-3, hand_kn, 0.05, "small-strain bar reaction at 2.5 mm vs the hand value lambda S A0");
    assert!(
        f_n * 1e-3 > 1.15 * published_kn,
        "small-strain option force {:.2} kN should exceed the published {published_kn} kN by more than 15 %",
        f_n * 1e-3
    );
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
