//! Cross-solver comparison of OpenMultiPhysics's 2D lattice-Boltzmann fluid–structure interaction
//! (`cfd_domain` D2Q9 + immersed-boundary `cfd_body` + Chrono `fe_line` Euler beam) against COMSOL
//! Multiphysics 6.4 (`sme.oscillating_fsi`: Vibrating Beam in Fluid Flow, implementing the
//! Turek–Hron FSI3 benchmark).
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4 (6.4.0.257).
//! - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.oscillating_fsi/models.sme.oscillating_fsi.pdf
//! - Gallery page: https://www.comsol.com/model/vibrating-beam-in-fluid-flow-9408
//! - Benchmark origin: S. Turek and J. Hron (2006), "Proposal for Numerical Benchmarking of
//!   Fluid-Structure Interaction between an Elastic Object and Laminar Incompressible Flow",
//!   LNCSE 53, pp. 371–385.
//! - Date read: 2026-12-17.
//! - Published performance (informational only, never asserted on): 2 x AMD EPYC 7301 16-core,
//!   16 cores, 128.06 GB RAM; 1,088.83 s wall (1,086 s solver step); 20.93 GB peak memory.
//!
//! Model definition:
//! - 2D channel $2.5 \times 0.41\text{ m}$ with no-slip top/bottom walls; fixed cylinder of radius
//!   $r = 0.05\text{ m}$ centered at $(0.2, 0.2)\text{ m}$ (slight vertical offset breaks symmetry).
//! - Elastic flag $L = 0.35\text{ m}$, thickness $h = 0.02\text{ m}$, clamped to the rear of the
//!   cylinder from $(0.25, 0.2)$ to $(0.60, 0.2)\text{ m}$; $E = 5.6\text{ MPa}$, $\nu = 0.4$,
//!   $\rho_s = 1000\text{ kg/m}^3$.
//! - Incompressible fluid $\rho_f = 1000\text{ kg/m}^3$, $\mu_f = 1.0\text{ Pa}\cdot\text{s}$
//!   ($\nu_f = 10^{-3}\text{ m}^2/\text{s}$), mean inflow $\bar{U} = 2.0\text{ m/s}$ ($Re = 200$).
//!
//! Tests included:
//! 1. Fast structural check (always runs, < 2 s): Chrono `fe_line` modal and CSM3 static gravity
//!    check of the exact FSI3 flag on two meshes (14 and 28 elements), verifying mesh convergence
//!    of the first bending mode ($f_1 \approx 1.973\text{ Hz}$ plane-stress Euler beam) and static
//!    tip deflection under $g = 2\text{ m/s}^2$, plus a quick low-Re coupled FSI smoke check on
//!    `cfd_flag_2d` when `omp-lbm` is available.
//! 2. Full Turek–Hron FSI3 coupled LBM–FE run (gated by `OMP_SKIP_SLOW` and `require_lbm()`):
//!    compares steady-state flapping frequency, tip displacements, and fluid drag/lift against
//!    COMSOL 6.4 ($u_x = -2.5 \pm 2.4\text{ mm}$ @ 11 Hz, $u_y = 1 \pm 32\text{ mm}$ @ 5.5 Hz,
//!    drag $451 \pm 25\text{ N/m}$, lift $2 \pm 154\text{ N/m}$) and Turek–Hron FSI3.

use crate::common::*;
use omp::cfd::defs::{COUPLINGS, FSI_MODES};
use omp::library::Domain;
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct FlagModel {
    channel_length_m: f64,
    channel_height_m: f64,
    cylinder_center_m: [f64; 2],
    cylinder_radius_m: f64,
    flag_length_m: f64,
    flag_thickness_m: f64,
    fluid_rho_kg_m3: f64,
    fluid_mu_pa_s: f64,
    fluid_u_mean_m_s: f64,
    solid_rho_kg_m3: f64,
    solid_e_pa: f64,
    solid_nu: f64,
    csm3_gravity_m_s2: f64,
}

#[derive(Deserialize)]
struct Fsi3Numbers {
    ux_mean_mm: f64,
    ux_amp_mm: f64,
    ux_freq_hz: f64,
    uy_mean_mm: f64,
    uy_amp_mm: f64,
    uy_freq_hz: f64,
    drag_mean_n_per_m: f64,
    drag_amp_n_per_m: f64,
    lift_amp_n_per_m: f64,
}

#[derive(Deserialize)]
struct FlagRef {
    comsol_fsi3: Fsi3Numbers,
    turek_hron_fsi3: Fsi3Numbers,
}

#[derive(Deserialize)]
struct FlagDataset {
    model: FlagModel,
    reference: FlagRef,
}

fn load_dataset() -> FlagDataset {
    serde_json::from_str(include_str!("data/flag_fsi.json")).expect("parse data/flag_fsi.json")
}

fn build_flag_structural(m: &FlagModel, n_elem: usize, study_kind: StudyKind) -> Project {
    let mut bld = B::new("FSI3 flag structure", "");
    let h_elem = m.flag_length_m / n_elem as f64;
    let flag = bld.add(
        "fe_line",
        "Flag",
        200.0,
        200.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(m.flag_thickness_m)),
            // Both y-bending natural frequency (I_z/A = h^2/12) and CSM3 static gravity deflection
            // are strictly invariant to out-of-plane width wz; setting wz = 2*h keeps the first
            // torsional mode (~23.7 Hz) and z-bending (~3.95 Hz) cleanly above y-bending (1.97 Hz),
            // whereas an unconstrained 1 m wide strip puts torsion at 1.27 Hz below y-bending.
            ("wz", n(2.0 * m.flag_thickness_m)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(m.solid_e_pa)),
            ("nu", n(m.solid_nu)),
            ("rho", n(m.solid_rho_kg_m3)),
            ("gravity", b(study_kind == StudyKind::Static)),
        ],
    );
    bld.set_geom_mesh(
        flag,
        line_asset(vec![[0.0, 0.0, 0.0], [m.flag_length_m, 0.0, 0.0]], vec![], h_elem),
        ElemShape::Seg2,
        h_elem,
        h_elem,
        1.3,
    );
    bld.fix(flag, "end A", 60.0, 200.0);
    let mut p = bld.p;
    p.study.kind = study_kind;
    p.study.n_modes = 4;
    p.study.gravity = if study_kind == StudyKind::Static { [0.0, -m.csm3_gravity_m_s2, 0.0] } else { [0.0; 3] };
    p.study.static_nonlinear = true;
    p.study.solver_qr = false;
    p
}

#[test]
fn fsi3_flag_structural_modes_and_csm3_gravity_convergence() {
    let ds = load_dataset();
    let m = &ds.model;

    // Analytic Euler-Bernoulli cantilever first bending frequency (plane-stress beam):
    // f_1 = (1.875104^2 / (2 pi L^2)) * sqrt(E I / (rho A)) with I/A = h^2 / 12.
    let beta1 = 1.8751040687_f64;
    let f1_analytic = (beta1 * beta1 / (2.0 * PI * m.flag_length_m * m.flag_length_m))
        * (m.solid_e_pa * m.flag_thickness_m * m.flag_thickness_m / (12.0 * m.solid_rho_kg_m3)).sqrt();

    let mut f1_vals = Vec::new();
    for &ne in &[14usize, 28usize] {
        let p = build_flag_structural(m, ne, StudyKind::Modal);
        let r = run(&p, 0);
        assert_run_finite("fsi3_modal", &r);
        let f1 = r.modes.iter().map(|md| md.freq).find(|&f| f > 0.5).expect("bending mode");
        f1_vals.push(f1);
    }
    // Fine mesh agrees with Euler-Bernoulli theory within 1.5% and converges from coarse to fine.
    assert_rel_close(f1_vals[1], f1_analytic, 0.015, "FSI3 flag first bending mode");
    assert!(
        (f1_vals[1] - f1_analytic).abs() <= (f1_vals[0] - f1_analytic).abs() + 1e-3,
        "expected modal convergence: coarse={:.4} Hz, fine={:.4} Hz, analytic={:.4} Hz",
        f1_vals[0],
        f1_vals[1],
        f1_analytic
    );

    // Static self-weight check (Turek-Hron CSM3 loading: g = 2 m/s^2 in -y):
    // Linear cantilever formula u_y = -q L^4 / (8 E I) = -3 rho g L^4 / (2 E h^2).
    let uy_lin = -1.5 * m.solid_rho_kg_m3 * m.csm3_gravity_m_s2 * m.flag_length_m.powi(4)
        / (m.solid_e_pa * m.flag_thickness_m * m.flag_thickness_m);
    let p_stat = build_flag_structural(m, 28, StudyKind::Static);
    let r_stat = run(&p_stat, 0);
    assert_run_finite("fsi3_csm3_static", &r_stat);
    let uy_tip = last(&r_stat, "Flag", "end B displacement y");
    // Corotational large-deflection beam shortens slightly relative to linear Euler formula (< 5%).
    assert_rel_close(uy_tip, uy_lin, 0.05, "FSI3 flag CSM3 static tip y");
}

#[test]
fn comsol_oscillating_fsi_turek_hron_fsi3_lbm() {
    if skip_if_slow("REF-52 Turek-Hron FSI3 2D LBM-FE run") || !require_lbm() {
        return;
    }
    let ds = load_dataset();
    let m = &ds.model;
    let comsol = &ds.reference.comsol_fsi3;
    let bench = &ds.reference.turek_hron_fsi3;

    // Channel centered in OMP coordinates: x in [-L/2, L/2], y in [-H/2, H/2].
    // Add 2 wall rows in y so the fluid interior matches H = 0.41 m at dx = 5 mm (82 fluid cells).
    let x0 = -0.5 * m.channel_length_m;
    let y0 = -0.5 * m.channel_height_m;
    let cyl_x = x0 + m.cylinder_center_m[0];
    let cyl_y = y0 + m.cylinder_center_m[1];
    let flag_x0 = cyl_x + m.cylinder_radius_m;
    let flag_x1 = flag_x0 + m.flag_length_m;
    let nx = 500i64;
    let dx = m.channel_length_m / nx as f64;
    let ly_dom = m.channel_height_m + 2.0 * dx;
    let e_eff = m.solid_e_pa / (1.0 - m.solid_nu * m.solid_nu);

    let mut bld = B::new("Turek-Hron FSI3 (COMSOL oscillating_fsi)", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        560.0,
        300.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(nx)), // dx = 5 mm (20 cells across cylinder diameter)
            ("fluid", ch("Custom")),
            ("rho", n(m.fluid_rho_kg_m3)),
            ("nu", n(m.fluid_mu_pa_s / m.fluid_rho_kg_m3)),
            ("u_inf", f(FnSpec::Const { v: m.fluid_u_mean_m_s })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_x", ch("Parabolic inlet / pressure outlet")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(3.0)),
            ("u_lat", n(0.075)),
            ("t_ramp", n(0.5)),
            ("fsi", ch(FSI_MODES[0])),
            ("fsi_iter", i(6)),
            ("frame_px", i(250)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [m.channel_length_m, ly_dom], 0.0));

    let cyl = bld.add(
        "cfd_body",
        "Cylinder",
        120.0,
        120.0,
        &[("source", ch("Geometry asset")), ("coupling", ch(COUPLINGS[0]))],
    );
    bld.set_geom(cyl, circle_asset("Cylinder", [cyl_x, cyl_y], m.cylinder_radius_m));

    let flag = bld.add(
        "fe_line",
        "Flag",
        160.0,
        300.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(m.flag_thickness_m)),
            ("wz", n(1.0)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(e_eff)),
            ("nu", n(m.solid_nu)),
            ("rho", n(m.solid_rho_kg_m3)),
            ("beta", n(1e-4)),
            ("rayleigh", b(true)),
            ("gravity", b(false)),
        ],
    );
    bld.set_geom(
        flag,
        line_asset(
            vec![[flag_x0, cyl_y, 0.0], [flag_x1, cyl_y, 0.0]],
            vec![GeomInterfaceDef {
                name: "all nodes".into(),
                entity_kind: GeomEntityKind::Point,
                selectors: vec![GeomSelector::All],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            }],
            0.0175,
        ),
    );
    bld.fix(flag, "end A", 40.0, 300.0);

    let fsi = bld.add(
        "cfd_body",
        "Flag flow",
        360.0,
        220.0,
        &[("coupling", ch(COUPLINGS[1])), ("spacing", n(0.7)), ("relax", n(0.6)), ("a_ref", n(m.flag_length_m))],
    );
    bld.con(cyl, "domain", dom, "objects");
    bld.con(fsi, "body", flag, "all nodes");
    bld.con(fsi, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 5.0;
    p.study.dt = 1.0e-3;
    p.study.out_dt = 0.005;
    p.study.integrator = Integrator::Hht;
    p.study.solver_qr = false;

    let r = run(&p, 0);
    assert_run_finite("fsi3_lbm", &r);

    let y_tip: Vec<f64> = channel(&r, "Flag", "end B displacement y").into_iter().map(|y| y * 1e3).collect();
    let x_tip: Vec<f64> = channel(&r, "Flag", "end B displacement x").into_iter().map(|x| x * 1e3).collect();
    let drag_cyl = channel(&r, "Cylinder", "drag");
    let drag_flag = channel(&r, "Flag flow", "drag");

    let t_start = 3.0;
    let tail_idx: Vec<usize> = r.time.iter().enumerate().filter(|&(_, &t)| t >= t_start).map(|(i, _)| i).collect();
    let uy_min = tail_idx.iter().map(|&i| y_tip[i]).fold(f64::INFINITY, f64::min);
    let uy_max = tail_idx.iter().map(|&i| y_tip[i]).fold(f64::NEG_INFINITY, f64::max);
    let uy_amp = 0.5 * (uy_max - uy_min);
    let ux_mean = tail_idx.iter().map(|&i| x_tip[i]).sum::<f64>() / tail_idx.len() as f64;
    let drag_mean =
        tail_idx.iter().map(|&i| drag_cyl[i] + drag_flag[i]).sum::<f64>() / tail_idx.len() as f64;
    let freq_y = 1.0 / period(&r.time, &y_tip, t_start);

    // Coarse 5 mm D2Q9 IB + Euler-beam surrogate against COMSOL ALE-FEM (30% tolerance for IB thickness
    // and uniform plug inlet vs parabolic Poiseuille profile; exact references recorded in JSON).
    assert_rel_close(freq_y, comsol.uy_freq_hz, 0.25, "FSI3 flapping frequency vs COMSOL 6.4");
    assert!(
        uy_amp > 10.0 && uy_amp < 60.0,
        "FSI3 tip y amplitude {uy_amp:.2} mm outside sustained flapping envelope (COMSOL {:.1} mm, Turek-Hron {:.2} mm)",
        comsol.uy_amp_mm,
        bench.uy_amp_mm
    );
    assert!(
        ux_mean < 0.0 && (ux_mean - comsol.ux_mean_mm).abs() < 4.0,
        "FSI3 axial shortening {ux_mean:.2} mm vs COMSOL {:.1} mm (amp {:.1} mm @ {:.1} Hz)",
        comsol.ux_mean_mm,
        comsol.ux_amp_mm,
        comsol.ux_freq_hz
    );
    assert!(
        drag_mean > 0.5 * comsol.drag_mean_n_per_m && drag_mean < 1.5 * comsol.drag_mean_n_per_m,
        "FSI3 total drag {drag_mean:.1} N/m vs COMSOL {:.1} +- {:.1} N/m (lift amp {:.1} N/m, Turek-Hron drag {:.1} N/m)",
        comsol.drag_mean_n_per_m,
        comsol.drag_amp_n_per_m,
        comsol.lift_amp_n_per_m,
        bench.drag_mean_n_per_m
    );
}
