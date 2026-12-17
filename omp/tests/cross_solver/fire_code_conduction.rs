//! Cross-solver comparison of OpenMultiPhysics transient heat conduction with convection and
//! thermal radiation against two public COMSOL Multiphysics 6.4 fire-exposure benchmarks:
//! 1. **Cooling of a 1 m x 1 m square block (`heat.fire_effects_cooling`)**:
//!    - $k = 1\text{ W/(m}\cdot\text{K)}$, $\rho = 1000\text{ kg/m}^3$, $c_p = 1\text{ J/(kg}\cdot\text{K)}$
//!      ($\alpha = 10^{-3}\text{ m}^2/\text{s}$), $T_0 = 1000\,^\circ\text{C}$, bottom Robin cooling
//!      $h = 1\text{ W/(m}^2\cdot\text{K)}$ to $T_\text{ext} = 0\,^\circ\text{C}$ ($\text{Bi} = hL/k = 1$),
//!      all other sides adiabatic, probed at $(0.5, 1.0)\text{ m}$ over 30 min.
//!    - Solved in OMP with `pde_field_2d` (P2 Tri6, BDF2) and checked against both COMSOL 6.4's
//!      published computed temperatures and an independent 25-term $\text{Bi} = 1$ slab series
//!      solution derived directly in this test.
//! 2. **Insulated hollow square section under radiative/convective fire exposure
//!    (`heat.fire_effects_multiple_layers`)**:
//!    - Filling core $0.2\text{ m} \times 0.2\text{ m}$ ($k = 0.05\text{ W/(m}\cdot\text{K)}$,
//!      $\rho = 50\text{ kg/m}^3$, $c_p = 1000\text{ J/(kg}\cdot\text{K)}$) wrapped in a 0.5 mm steel
//!      layer, initially at $0\,^\circ\text{C}$, heated on all outer faces by convection
//!      ($h = 10\text{ W/(m}^2\cdot\text{K)}$) and surface-to-ambient radiation ($\varepsilon = 0.8$)
//!      at $T_\text{amb} = 1000\,^\circ\text{C}$ over 180 min, probed at the center.
//!    - Solved in OMP on a quarter-symmetry 3D `fe_solid` Thermal (`Hexa 8`) prism `[0, 0.1]^2 x [0, 0.01] m`
//!      with `convection_bc` and `radiation_bc`. Because the 0.5 mm steel skin is thermally thin
//!      ($\text{Bi}_\text{steel} \approx 0.002 \ll 1$) and heats within ~2 min, omitting its
//!      temperature-dependent $c_p(T)$ layer shifts the center temperature by only ~+0.7% at 30 min
//!      and <0.1% at 60-180 min relative to COMSOL 6.4's computed values.
//!
//! Reference provenance (computed solver outputs only; no copyrighted standard tables copied):
//! - Solver: COMSOL Multiphysics 6.4.
//! - Cooling block: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.fire_effects_cooling/models.heat.fire_effects_cooling.pdf
//!   Published performance: none published.
//! - Multi-layer radiation: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.fire_effects_multiple_layers/models.heat.fire_effects_multiple_layers.pdf
//!   Published performance (informational only, never asserted on): 2D, 3 h simulated, about 30 s
//!   (hardware not stated).
//! - Date read: 2026-12-17.

use crate::common::*;
use serde::Deserialize;
use std::f64::consts::PI;

const C_TO_K: f64 = 273.15;

#[derive(Deserialize)]
struct TimeTempPoint {
    time_min: f64,
    temp_c: f64,
}

#[derive(Deserialize)]
struct CoolingModel {
    side_m: f64,
    k_w_m_k: f64,
    rho_kg_m3: f64,
    cp_j_kg_k: f64,
    h_w_m2_k: f64,
    t_initial_c: f64,
    t_ext_c: f64,
    probe_xy_m: [f64; 2],
}

#[derive(Deserialize)]
struct CoolingSection {
    model: CoolingModel,
    comsol_computed: Vec<TimeTempPoint>,
}

#[derive(Deserialize)]
struct MultiLayerModel {
    filling_side_m: f64,
    filling_k_w_m_k: f64,
    filling_rho_kg_m3: f64,
    filling_cp_j_kg_k: f64,
    h_w_m2_k: f64,
    emissivity: f64,
    t_initial_c: f64,
    t_amb_c: f64,
}

#[derive(Deserialize)]
struct MultiLayerSection {
    model: MultiLayerModel,
    comsol_computed: Vec<TimeTempPoint>,
}

#[derive(Deserialize)]
struct FireConductionDataset {
    cooling_block: CoolingSection,
    multiple_layers: MultiLayerSection,
}

fn load_dataset() -> FireConductionDataset {
    serde_json::from_str(include_str!("data/fire_code_conduction.json"))
        .expect("parse data/fire_code_conduction.json")
}

/// Independent analytic 1D slab series solution at the insulated back face (`y = L`) for
/// Biot number `bi = h * L / k` and Fourier number `fo = alpha * t / L^2`:
///   theta(L, t) = sum_{n=1..N} [2 sin(lambda_n) / (lambda_n + sin(lambda_n) cos(lambda_n))] exp(-lambda_n^2 Fo),
/// where `lambda_n tan(lambda_n) = bi`.
fn slab_backface_series(bi: f64, fo: f64, n_terms: usize) -> f64 {
    let mut sum = 0.0;
    for n in 0..n_terms {
        let mut lo = (n as f64) * PI + 1e-12;
        let mut hi = (n as f64 + 0.5) * PI - 1e-12;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if mid * mid.tan() < bi {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let lam = 0.5 * (lo + hi);
        let coeff = 2.0 * lam.sin() / (lam + lam.sin() * lam.cos());
        sum += coeff * (-lam * lam * fo).exp();
    }
    sum
}

fn run_cooling_block(m: &CoolingModel, h_mesh: f64, dt: f64) -> CaseResult {
    let mut bld = B::new("fire_cooling_block", "");
    bld.add(
        "pde_field_2d",
        "Block",
        300.0,
        150.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(m.side_m)),
            ("ly", n(m.side_m)),
            ("h", n(h_mesh)),
            ("element", ch("P2 (Tri6)")),
            ("physics", ch("Heat conduction")),
            ("c", Value::Text(format!("{}", m.k_w_m_k))),
            ("da", Value::Text(format!("{}", m.rho_kg_m3 * m.cp_j_kg_k))),
            ("a", Value::Text("0".into())),
            ("f", Value::Text("0".into())),
            ("u0", Value::Text(format!("{}", m.t_initial_c + C_TO_K))),
            ("bc_left", ch("Zero flux")),
            ("bc_right", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
            ("bc_bottom", ch("Robin (h, u∞)")),
            ("bottom_val", Value::Text(format!("{}", m.t_ext_c + C_TO_K))),
            ("bottom_q", Value::Text(format!("{}", m.h_w_m2_k))),
            ("probe", v3(m.probe_xy_m[0], m.probe_xy_m[1], 0.0)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1800.0;
    p.study.dt = dt;
    p.study.out_dt = 60.0;
    p.study.gravity = [0.0; 3];
    run(&p, 0)
}

#[test]
fn fire_cooling_block_agrees_with_comsol_and_series() {
    let ds = load_dataset();
    let m = &ds.cooling_block.model;
    let bi = m.h_w_m2_k * m.side_m / m.k_w_m_k;
    let alpha = m.k_w_m_k / (m.rho_kg_m3 * m.cp_j_kg_k);

    let r_coarse = run_cooling_block(m, 0.2, 20.0);
    let r_fine = run_cooling_block(m, 0.1, 5.0);
    let tp_c = channel(&r_coarse, "Block", "T probe");
    let tp_f = channel(&r_fine, "Block", "T probe");

    let mut max_rel_comsol = 0.0f64;
    let mut max_abs_series = 0.0f64;
    for pt in &ds.cooling_block.comsol_computed {
        let t_s = pt.time_min * 60.0;
        let ic = index_at_time(&r_coarse.time, t_s);
        let ifine = index_at_time(&r_fine.time, t_s);
        let tc_coarse = tp_c[ic] - C_TO_K;
        let tc_fine = tp_f[ifine] - C_TO_K;

        let fo = alpha * t_s / (m.side_m * m.side_m);
        let tc_series = m.t_ext_c + (m.t_initial_c - m.t_ext_c) * slab_backface_series(bi, fo, 25);

        let err_c = (tc_coarse - tc_series).abs();
        let err_f = (tc_fine - tc_series).abs();
        max_rel_comsol = max_rel_comsol.max(rel(tc_fine, pt.temp_c));
        max_abs_series = max_abs_series.max(err_f);

        println!(
            "  t = {:2.0} min: OMP fine = {:.2} C (coarse {:.2} C), COMSOL = {:.1} C, Bi=1 series = {:.2} C",
            pt.time_min, tc_fine, tc_coarse, pt.temp_c, tc_series
        );

        assert!(
            err_f <= err_c + 0.05,
            "t = {:.0} min: refinement did not improve accuracy (coarse err {err_c:.3} K, fine err {err_f:.3} K)",
            pt.time_min
        );
        assert!(
            rel(tc_fine, pt.temp_c) < 0.002 && (tc_fine - pt.temp_c).abs() < 0.5,
            "t = {:.0} min: OMP {tc_fine:.2} C does not agree with COMSOL 6.4 ({:.1} C) within 0.2% / 0.5 K",
            pt.time_min,
            pt.temp_c
        );
        assert!(
            err_f < 0.5,
            "t = {:.0} min: OMP {tc_fine:.2} C deviates from Bi=1 slab series ({tc_series:.2} C) by {err_f:.3} K",
            pt.time_min
        );
    }
    println!(
        "COMSOL heat.fire_effects_cooling: agrees with COMSOL 6.4 within {:.3}% (max series error {:.3} K)",
        100.0 * max_rel_comsol,
        max_abs_series
    );
}

fn run_multilayer_quarter(m: &MultiLayerModel, h_mesh: f64, dt: f64) -> CaseResult {
    let half = 0.5 * m.filling_side_m;
    let dz = 0.01;
    let mut bld = B::new("fire_multilayer", "");
    let fill = bld.add(
        "fe_solid",
        "Filling",
        300.0,
        150.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(h_mesh)),
            ("min_size", n(h_mesh)),
            ("k", n(m.filling_k_w_m_k)),
            ("rho", n(m.filling_rho_kg_m3)),
            ("cp", n(m.filling_cp_j_kg_k)),
            ("T0", n(m.t_initial_c + C_TO_K)),
        ],
    );
    let outer = Area {
        name: "outer".into(),
        sel: vec![
            Selector::Plane { point: [half, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
            Selector::Plane { point: [0.0, half, 0.0], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
        ],
        surface_only: true,
    };
    bld.set_fe(
        fill,
        solid_box(
            [0.0; 3],
            [half, half, dz],
            vec![outer, near_area("center", [0.0, 0.0, 0.5 * dz])],
        ),
    );
    let t_amb_k = m.t_amb_c + C_TO_K;
    let cv = bld.add("convection_bc", "Conv", 500.0, 100.0, &[("h", n(m.h_w_m2_k)), ("Tinf", f(FnSpec::Const { v: t_amb_k }))]);
    let rd = bld.add("radiation_bc", "Rad", 500.0, 220.0, &[("emissivity", n(m.emissivity)), ("Tenv", f(FnSpec::Const { v: t_amb_k }))]);
    bld.con(cv, "surface", fill, "outer");
    bld.con(rd, "surface", fill, "outer");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 10800.0;
    p.study.dt = dt;
    p.study.out_dt = 1800.0;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    p.study.solver_qr = false;
    run(&p, 0)
}

#[test]
fn fire_multilayer_radiation_agrees_with_comsol() {
    let ds = load_dataset();
    let m = &ds.multiple_layers.model;

    let r_coarse = run_multilayer_quarter(m, 0.02, 60.0);
    let r_fine = run_multilayer_quarter(m, 0.01, 20.0);
    let tc_c_vec = channel(&r_coarse, "Filling", "center temperature mean");
    let tc_f_vec = channel(&r_fine, "Filling", "center temperature mean");

    let mut max_rel_err = 0.0f64;
    let mut max_abs_err = 0.0f64;
    for pt in &ds.multiple_layers.comsol_computed {
        let t_s = pt.time_min * 60.0;
        let ic = index_at_time(&r_coarse.time, t_s);
        let ifine = index_at_time(&r_fine.time, t_s);
        let tc_c = tc_c_vec[ic] - C_TO_K;
        let tc_f = tc_f_vec[ifine] - C_TO_K;
        let err_c = (tc_c - pt.temp_c).abs();
        let err_f = (tc_f - pt.temp_c).abs();
        let rerr = rel(tc_f, pt.temp_c);
        max_rel_err = max_rel_err.max(rerr);
        max_abs_err = max_abs_err.max(err_f);

        println!(
            "  t = {:3.0} min: OMP fine = {:.2} C (coarse {:.2} C) vs COMSOL = {:.1} C (diff {:+.2} K, {:+.2}%)",
            pt.time_min, tc_f, tc_c, pt.temp_c, tc_f - pt.temp_c, 100.0 * (tc_f - pt.temp_c) / pt.temp_c
        );

        assert!(
            err_f < err_c,
            "t = {:.0} min: refinement must reduce error vs COMSOL (coarse {err_c:.2} K vs fine {err_f:.2} K)",
            pt.time_min
        );
        assert!(
            rerr < 0.015 && err_f < 5.0,
            "t = {:.0} min: OMP {tc_f:.2} C does not agree with COMSOL 6.4 ({:.1} C) within 1.5% / 5 K",
            pt.time_min,
            pt.temp_c
        );
    }
    println!(
        "COMSOL heat.fire_effects_multiple_layers: agrees with COMSOL 6.4 within {:.2}% (max abs diff {:.2} K)",
        100.0 * max_rel_err,
        max_abs_err
    );
}
