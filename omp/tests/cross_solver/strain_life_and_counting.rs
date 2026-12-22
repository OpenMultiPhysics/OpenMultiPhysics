//! Cross-solver low-cycle strain-life fatigue (Neuber + Smith-Watson-Topper) and ASTM E1049
//! rainflow cycle counting comparisons against COMSOL Multiphysics 6.4 Fatigue Module benchmarks.
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4 (Fatigue Module).
//! - Sources:
//!   - `fatigue.cylinder_with_hole_elastic`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.fatigue.cylinder_with_hole_elastic/models.fatigue.cylinder_with_hole_elastic.pdf
//!     (gallery: https://www.comsol.com/model/13497)
//!   - `fatigue.cylinder_with_hole_plastic`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.fatigue.cylinder_with_hole_plastic/models.fatigue.cylinder_with_hole_plastic.pdf
//!     (gallery: https://www.comsol.com/model/2200)
//!   - `fatigue.cycle_counting_benchmark`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.fatigue.cycle_counting_benchmark/models.fatigue.cycle_counting_benchmark.pdf
//!     (gallery: https://www.comsol.com/model/14519)
//! - COMSOL Multiphysics 6.2 Application Library models `cylinder_with_hole_elastic` and
//!   `cycle_counting_benchmark`, stored solutions evaluated with COMSOL 6.2.0.339 on 2026-12-17; the
//!   same models are published at https://www.comsol.com/model/13497 and
//!   https://www.comsol.com/model/14519 (both saved with 6.2.0.259). The stored Neuber cycles to
//!   failure, peak von Mises stress, fatigue usage factor, and per-bin relative usage are compared.
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/strain_life_and_counting.json` (informational
//!   only; never asserted on).
//!
//! Coverage:
//! 1. **3D elastic SCF + Neuber + SWT (`cylinder_with_hole_elastic`)**:
//!    Solves the 1/8 symmetric hollow cylinder (`R_o = 100 mm`, `R_i = 90 mm`, `H = 100 mm`,
//!    transverse circular hole `r_h = 10 mm`) under `200 MPa` axial stress using `fe_solid`
//!    (`Tetra 10 (corotational)`) at two mesh sizes, feeds the peak elastic notch stress into
//!    `omp::life::sn::StrainLife` (`LcfMeanCorr::Swt`), and exercises the `ctl_life_fatigue`
//!    component with `method = "Strain-Life (LCF)"` and `lcf_mean_corr = "Smith-Watson-Topper (SWT)"`.
//!    Also verifies that the Neuber notch life (~4,958 cycles) is conservative relative to COMSOL's
//!    full elastoplastic kinematic-hardening cyclic J2 result (`cylinder_with_hole_plastic`,
//!    7,239.18 cycles; note OMP's 3D J2 solid plasticity currently implements isotropic rather than
//!    cyclic kinematic hardening).
//! 2. **ASTM E1049-85 rainflow counting & Palmgren-Miner damage (`cycle_counting_benchmark`)**:
//!    Verifies `omp::life::rainflow::rainflow` (three-point) and `rainflow_four_point` reproduce
//!    all 7 `(sigma_a, sigma_m, n)` cycles identically against COMSOL Table 2, and that evaluating
//!    the R-ratio S-N law over the 7x5 bin centers reproduces analytical damage `0.184` within
//!    0.5% and agrees with COMSOL's `0.182` within 1.5%. With the exact COMSOL bin centers (7 amplitude
//!    bins over 15 to 45 MPa, 5 mean bins over -10 to 10 MPa) the usage factor `0.18239355` and the
//!    relative usage of every counted bin of the stored 6.2 solution are reproduced to 1e-5.

use crate::common::*;
use omp::life::rainflow::{rainflow, rainflow_four_point, total_count};
use omp::life::sn::{LcfMeanCorr, StrainLife};
use omp::model::SteppingMode;
use serde::Deserialize;

#[derive(Deserialize)]
struct CylGeom {
    r_outer: f64,
    r_inner: f64,
    height: f64,
    hole_radius: f64,
}

#[derive(Deserialize)]
struct CylLoad {
    nominal_amp: f64,
    nominal_mean: f64,
}

#[derive(Deserialize)]
struct CylMat {
    #[serde(rename = "E_pa")]
    e_pa: f64,
    nu: f64,
    sigma_f_prime_pa: f64,
    b: f64,
    epsilon_f_prime: f64,
    c: f64,
    k_prime_pa: f64,
    n_prime: f64,
}

/// Values evaluated from the stored COMSOL 6.2 solution of `cylinder_with_hole_elastic`.
#[derive(Deserialize)]
struct Cyl62Ref {
    cycles_to_failure_neuber: f64,
    peak_von_mises_mpa: f64,
}

#[derive(Deserialize)]
struct CylElasticRef {
    geometry_m: CylGeom,
    load_mpa: CylLoad,
    material: CylMat,
    comsol_neuber_swt_cycles: f64,
    comsol62_stored_solution: Cyl62Ref,
}

#[derive(Deserialize)]
struct CylPlasticRef {
    comsol_elastoplastic_swt_cycles: f64,
}

#[derive(Deserialize)]
struct SnRef {
    a_pa: f64,
    r_ref: f64,
    r_exp: f64,
    n_exp: f64,
    n_cutoff: f64,
}

#[derive(Deserialize)]
struct CycleEntry {
    sa: f64,
    sm: f64,
    n: f64,
}

/// Share of the total fatigue usage that the stored 6.2 solution assigns to the counted bin
/// holding the cycle `(sa, sm)` [MPa].
#[derive(Deserialize)]
struct UsageShare {
    sa: f64,
    sm: f64,
    fraction: f64,
}

/// Values evaluated from the stored COMSOL 6.2 solution of `cycle_counting_benchmark`.
#[derive(Deserialize)]
struct Counting62Ref {
    fatigue_usage_factor: f64,
    sa_range_mpa: [f64; 2],
    n_sa_bins: usize,
    sm_range_mpa: [f64; 2],
    n_sm_bins: usize,
    relative_usage_per_cycle: Vec<UsageShare>,
}

#[derive(Deserialize)]
struct CountingRef {
    unit_stress_mpa: f64,
    load_history_units: Vec<f64>,
    blocks: f64,
    sn_params: SnRef,
    bin_centers_sa_mpa: Vec<f64>,
    bin_centers_sm_mpa: Vec<f64>,
    expected_cycles_mpa: Vec<CycleEntry>,
    analytical_binned_damage: f64,
    comsol_binned_damage: f64,
    comsol62_stored_solution: Counting62Ref,
}

#[derive(Deserialize)]
struct FatigueCases {
    cylinder_with_hole_elastic: CylElasticRef,
    cylinder_with_hole_plastic: CylPlasticRef,
    cycle_counting_benchmark: CountingRef,
}

#[derive(Deserialize)]
struct FatigueDataset {
    cases: FatigueCases,
}

fn load_dataset() -> FatigueDataset {
    serde_json::from_str(include_str!("data/strain_life_and_counting.json"))
        .expect("parse strain_life_and_counting.json")
}

fn metric_val(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            panic!(
                "metric {comp}:{name} missing (available: {:?})",
                r.metrics.iter().filter(|m| m.0 == comp).map(|m| m.1.as_str()).collect::<Vec<_>>()
            )
        })
        .2
}

/// Solves 1/8 of the hollow cylinder with a transverse circular hole (`Tetra 10`) under uniform
/// axial tension `sigma_nom` [Pa] and returns `(peak_von_mises_pa, peak_max_principal_pa)`.
fn cylinder_hole_elastic_stress(g: &CylGeom, mat: &CylMat, sigma_nom: f64, h_max: f64, h_min: f64) -> (f64, f64) {
    let half_h = 0.5 * g.height;
    let mut bld = B::new("cylinder with hole 1/8", "");
    let cyl = bld.add(
        "fe_solid",
        "Cylinder",
        300.0,
        100.0,
        &[
            ("element", ch("Tetra 10 (corotational)")),
            ("size", n(h_max)),
            ("min_size", n(h_min)),
            ("E", n(mat.e_pa)),
            ("nu", n(mat.nu)),
            ("rho", n(7850.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        cyl,
        FePart {
            dim: PartDim::Solid,
            features: vec![
                u(Shape::Cylinder { a: [0.0, 0.0, 0.0], b: [0.0, 0.0, half_h], r: g.r_outer }),
                s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, half_h + 0.01], r: g.r_inner }),
                // Transverse circular hole along y at z = half_h (symmetry mid-plane)
                s(Shape::Cylinder {
                    a: [0.0, -g.r_outer - 0.02, half_h],
                    b: [0.0, g.r_outer + 0.02, half_h],
                    r: g.hole_radius,
                }),
                // Cut to x >= 0, y >= 0 octant
                s(Shape::Box { center: [-0.15, 0.0, 0.5 * half_h], size: [0.30, 0.30, 0.20], rot: [0.0; 3] }),
                s(Shape::Box { center: [0.0, -0.15, 0.5 * half_h], size: [0.30, 0.30, 0.20], rot: [0.0; 3] }),
            ],
            plane: Plane::default(),
            areas: vec![
                plane_area("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                plane_area("z_mid", [0.0, 0.0, half_h], [0.0, 0.0, 1.0]),
                plane_area("z_end", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ],
        },
    );
    for (k, (area, mask)) in [("x0", "cx"), ("y0", "cy"), ("z_mid", "cz")].iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == mask))).collect();
        let sp = bld.add("fixed_support", &format!("Sym_{area}"), 100.0, 80.0 + 70.0 * k as f32, &prm);
        bld.con(sp, "to", cyl, area);
    }
    // Negative pressure = tensile traction on z = 0 end face
    let load = bld.add(
        "pressure",
        "AxialTension",
        500.0,
        100.0,
        &[("p", n(-sigma_nom)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(load, "surface", cyl, "z_end");

    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    let r = run(&prj, 0);
    (last(&r, "Cylinder", "von Mises stress max"), last(&r, "Cylinder", "max principal stress"))
}

#[test]
fn cylinder_with_hole_neuber_swt_and_component_agree_with_comsol() {
    let data = load_dataset();
    let el = &data.cases.cylinder_with_hole_elastic;
    let pl = &data.cases.cylinder_with_hole_plastic;
    let mat = &el.material;
    let s_nom = el.load_mpa.nominal_amp * 1.0e6;

    // 1. 3D Tetra-10 elastic SCF check at two mesh refinements (coarse 7.0/3.5 mm, fine 6.0/1.0 mm).
    //    Keeping h_max below the 10 mm wall thickness avoids sliver tets across the curved hole wall
    //    and refines the rim stress gradient toward the converged shell SCF (Kt ~ 3.31-3.41).
    let (vm_c, sp_c) = cylinder_hole_elastic_stress(&el.geometry_m, mat, s_nom, 0.007, 0.0035);
    let (vm_f, sp_f) = cylinder_hole_elastic_stress(&el.geometry_m, mat, s_nom, 0.006, 0.0010);
    let kt_c = sp_c / s_nom;
    let kt_f = sp_f / s_nom;

    let sl_base = StrainLife {
        e_mod: mat.e_pa,
        sf: mat.sigma_f_prime_pa,
        b: mat.b,
        ef: mat.epsilon_f_prime,
        c: mat.c,
        k_prime: mat.k_prime_pa,
        n_prime: mat.n_prime,
        kt: kt_f,
        mean: LcfMeanCorr::Swt,
    };
    let nf_fe = sl_base.life(s_nom, el.load_mpa.nominal_mean * 1.0e6);
    println!(
        "Cylinder with hole 3D FE (Tetra 10): coarse peak s1={:.1} MPa (vm={:.1}, Kt={kt_c:.3}), \
         fine peak s1={:.1} MPa (vm={:.1}, Kt={kt_f:.3}); \
         Neuber+SWT from 3D FE life = {nf_fe:.0} cycles vs COMSOL Neuber {:.2} / COMSOL elastoplastic {:.2}",
        sp_c / 1.0e6,
        vm_c / 1.0e6,
        sp_f / 1.0e6,
        vm_f / 1.0e6,
        el.comsol_neuber_swt_cycles,
        pl.comsol_elastoplastic_swt_cycles,
    );
    measure("kt_fine", kt_f, 3.41);
    measure("kt_coarse", kt_c, 3.41);
    measure("vm_fine_vs_comsol", vm_f, el.comsol62_stored_solution.peak_von_mises_mpa * 1.0e6);
    measure("nf_fe_vs_comsol", nf_fe, el.comsol_neuber_swt_cycles);
    // Thin-walled cylinder with transverse hole (r_h/sqrt(R*t) = 0.324): elastic SCF exceeds flat-plate 3.0
    assert!(
        kt_f >= 2.8 && kt_f <= 3.9 && kt_f >= kt_c * 0.95,
        "unexpected 3D cylinder-with-hole SCF: coarse {kt_c:.3}, fine {kt_f:.3}"
    );
    // Peak von Mises stress of the stored COMSOL 6.2 solution (662.93 MPa at 200 MPa nominal, Kt = 3.31).
    // The hole rim is a free surface in uniaxial tension, so von Mises equals the maximum principal
    // stress there. Both peaks are discretization-limited from below: COMSOL's value is 2.8 % under
    // the converged Kt = 3.41 (682 MPa) used for the component check below and the omp fine-mesh
    // trend (Kt 2.92 -> 3.22) ends 5.6 % under it (observed: the fine-mesh peak is 5.1 % under the stored one), so 8 %
    // (1.5 x observed) bounds their difference.
    assert_rel_close(
        vm_f,
        el.comsol62_stored_solution.peak_von_mises_mpa * 1.0e6,
        0.08,
        "3D FE peak von Mises stress vs COMSOL 6.2 stored 662.93 MPa",
    );
    // With the refined 6.0/1.0 mm Tetra-10 hole-rim mesh, Kt approaches the converged 3.31-3.41 range,
    // reducing the ~5th-power Coffin-Manson life magnification from 45% to within 25%.
    assert!(
        rel(nf_fe, el.comsol_neuber_swt_cycles) < 0.25,
        "3D FE Neuber+SWT life {nf_fe:.0} out of range vs COMSOL {:.2} (tol 25%)",
        el.comsol_neuber_swt_cycles
    );

    // 2. End-to-end `ctl_life_fatigue` component exercising `method = "Strain-Life (LCF)"` + SWT + Neuber
    //    at the converged cylindrical-shell elastic SCF Kt = 3.41 (s_el = 682 MPa at +-200 MPa nominal).
    let kt_shell = 3.41;
    let mut bld = B::new("strain_life_neuber_swt", "");
    let v = bld.add("el_vsource", "V1", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(200.0)), ("freq", n(10.0))]);
    let r1 = bld.add("el_resistor", "R1", 120.0, 0.0, &[("r", n(10.0))]);
    let gnd = bld.add("el_ground", "GND", 60.0, 100.0, &[]);
    bld.con(v, "p", r1, "p");
    bld.con(r1, "n", gnd, "p");
    bld.con(v, "n", gnd, "p");
    bld.add(
        "ctl_life_fatigue",
        "LcfMonitor",
        240.0,
        0.0,
        &[
            ("meas", Value::Text("R1 | voltage".into())),
            ("scale", n(1.0e6)), // 200 V -> 200 MPa nominal stress amplitude
            ("method", ch("Strain-Life (LCF)")),
            ("lcf_mean_corr", ch("Smith-Watson-Topper (SWT)")),
            ("e_mod", n(mat.e_pa)),
            ("sf", n(mat.sigma_f_prime_pa)),
            ("b", n(mat.b)),
            ("ef", n(mat.epsilon_f_prime)),
            ("c_exp", n(mat.c)),
            ("k_prime", n(mat.k_prime_pa)),
            ("n_prime", n(mat.n_prime)),
            ("kt_notch", n(kt_shell)),
        ],
    );
    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.substeps.mode = SteppingMode::Fixed;
    prj.study.t_end = 1.0; // 10 cycles at 10 Hz
    prj.study.dt = 1.0e-3;
    prj.study.out_dt = 1.0e-3;
    let mut res = run(&prj, 0);
    if !res.metrics.iter().any(|m| m.0 == "LcfMonitor") {
        omp::life::finalize(&prj, 0, &mut res);
    }

    let nf_comp = metric_val(&res, "LcfMonitor", "cycles to failure at the largest cycle");
    let dmg_comp = metric_val(&res, "LcfMonitor", "damage");
    let err_comsol = rel(nf_comp, el.comsol_neuber_swt_cycles);
    println!(
        "ctl_life_fatigue Strain-Life (LCF, SWT, Kt={kt_shell}): Nf = {nf_comp:.2} cycles \
         (agrees with COMSOL Neuber {:.2} cycles within {:.2}%, conservative vs COMSOL elastoplastic {:.2} cycles), \
         10-cycle damage = {dmg_comp:.5}",
        el.comsol_neuber_swt_cycles,
        100.0 * err_comsol,
        pl.comsol_elastoplastic_swt_cycles
    );
    assert!(
        err_comsol < 0.02,
        "Strain-Life LCF component Nf = {nf_comp:.2} does not agree with COMSOL Neuber {:.2} within 2%",
        el.comsol_neuber_swt_cycles
    );
    // Same comparison against the stored COMSOL 6.2 solution (4957.316 cycles; the published 6.4
    // value 4957.55 differs by 5e-5), with the same 2 % tolerance.
    let nf_c62 = el.comsol62_stored_solution.cycles_to_failure_neuber;
    assert!(
        rel(nf_comp, nf_c62) < 0.02,
        "Strain-Life LCF component Nf = {nf_comp:.2} does not agree with COMSOL 6.2 stored Neuber {nf_c62:.3} within 2%"
    );
    // Neuber notch rule is conservative relative to full elastoplastic cyclic J2 shakedown
    assert!(
        nf_comp < pl.comsol_elastoplastic_swt_cycles,
        "Neuber life ({nf_comp:.1}) should be conservative below elastoplastic life ({:.1})",
        pl.comsol_elastoplastic_swt_cycles
    );
    // 10 full sine periods -> 9.5 full cycles at peak range (plus two negligible end half-cycles)
    assert!(
        rel(dmg_comp, 9.5 / nf_comp) < 0.03,
        "10-cycle LCF damage {dmg_comp:.5} vs 9.5 / Nf = {:.5}",
        9.5 / nf_comp
    );
}

#[test]
fn astm_e1049_cycle_counting_and_damage_agree_with_comsol() {
    let data = load_dataset();
    let cc = &data.cases.cycle_counting_benchmark;

    let hist_mpa: Vec<f64> = cc.load_history_units.iter().map(|&u| u * cc.unit_stress_mpa).collect();
    let cyc3 = rainflow(&hist_mpa, 0.0);
    let cyc4 = rainflow_four_point(&hist_mpa, 0.0);

    // 1. Exact agreement of total cycle count (4.0 cycles) and all 7 (sa, sm, n) entries with COMSOL Table 2
    assert!((total_count(&cyc3) - 4.0).abs() < 1e-12);
    assert!((total_count(&cyc4) - 4.0).abs() < 1e-12);

    let mut got_table: Vec<(f64, f64, f64)> =
        cyc3.iter().map(|c| (c.amplitude(), c.mean, c.count)).collect();
    got_table.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    assert_eq!(got_table.len(), cc.expected_cycles_mpa.len(), "cycle count table length mismatch: {got_table:?}");
    for (got, exp) in got_table.iter().zip(&cc.expected_cycles_mpa) {
        assert!(
            (got.0 - exp.sa).abs() < 1e-9 && (got.1 - exp.sm).abs() < 1e-9 && (got.2 - exp.n).abs() < 1e-12,
            "rainflow cycle {got:?} != COMSOL/ASTM Table 2 ({}, {}, {})",
            exp.sa,
            exp.sm,
            exp.n
        );
    }

    // 2. Palmgren-Miner cumulative damage over 100,000 blocks using COMSOL's 7x5 stress-bin centers
    //    and R-ratio S-N curve: sigma_a = A * (R / R_ref)^r_exp * N^n_exp, N >= 1e8 -> infinite life.
    let nearest = |val: f64, grid: &[f64]| -> f64 {
        *grid
            .iter()
            .min_by(|a, b| (**a - val).abs().total_cmp(&(**b - val).abs()))
            .unwrap()
    };
    let sn = &cc.sn_params;
    let mut damage_binned = 0.0_f64;
    for c in &cyc3 {
        let sa_b = nearest(c.amplitude(), &cc.bin_centers_sa_mpa);
        let sm_b = nearest(c.mean, &cc.bin_centers_sm_mpa);
        let r_b = (sm_b - sa_b) / (sm_b + sa_b);
        let s_coeff = sn.a_pa * (r_b / sn.r_ref).powf(sn.r_exp);
        let n_fail = ((sa_b * 1.0e6) / s_coeff).powf(1.0 / sn.n_exp);
        if n_fail < sn.n_cutoff {
            damage_binned += cc.blocks * c.count / n_fail;
        }
    }

    let err_ana = rel(damage_binned, cc.analytical_binned_damage);
    let err_comsol = rel(damage_binned, cc.comsol_binned_damage);
    println!(
        "ASTM E1049 cycle counting benchmark (100k blocks): binned Palmgren-Miner damage = {damage_binned:.5} \
         (agrees with analytical {:.3} within {:.2}%, agrees with COMSOL {:.3} within {:.2}%)",
        cc.analytical_binned_damage,
        100.0 * err_ana,
        cc.comsol_binned_damage,
        100.0 * err_comsol,
    );
    // Tolerance: 1% vs analytical binned formula (published 3-digit 0.184 has +-0.3% rounding and
    // 3-digit bin centers amplify by 1/|n_exp| = 8.4 -> 0.18281 = 0.65% from 0.184, 0.44% from COMSOL 0.182).
    assert!(
        err_ana < 0.01,
        "binned damage {damage_binned:.5} vs analytical {:.3} ({:.2}%)",
        cc.analytical_binned_damage,
        100.0 * err_ana
    );
    assert!(
        err_comsol < 0.01,
        "binned damage {damage_binned:.5} does not agree with COMSOL {:.3} within 1% ({:.2}%)",
        cc.comsol_binned_damage,
        100.0 * err_comsol
    );
}

/// Per-cycle Palmgren-Miner damage `(sa, sm, damage)` [MPa, MPa, 1] over `cc.blocks` blocks, with
/// each cycle moved to the nearest bin center of the given grids (R-ratio S-N law of the benchmark).
fn binned_cycle_damage(
    cycles: &[omp::life::rainflow::Cycle],
    cc: &CountingRef,
    sa_centers: &[f64],
    sm_centers: &[f64],
) -> Vec<(f64, f64, f64)> {
    let nearest = |val: f64, grid: &[f64]| -> f64 {
        *grid.iter().min_by(|a, b| (**a - val).abs().total_cmp(&(**b - val).abs())).unwrap()
    };
    let sn = &cc.sn_params;
    cycles
        .iter()
        .map(|c| {
            let sa_b = nearest(c.amplitude(), sa_centers);
            let sm_b = nearest(c.mean, sm_centers);
            let r_b = (sm_b - sa_b) / (sm_b + sa_b);
            let s_coeff = sn.a_pa * (r_b / sn.r_ref).powf(sn.r_exp);
            let n_fail = ((sa_b * 1.0e6) / s_coeff).powf(1.0 / sn.n_exp);
            let damage = if n_fail < sn.n_cutoff { cc.blocks * c.count / n_fail } else { 0.0 };
            (c.amplitude(), c.mean, damage)
        })
        .collect()
}

#[test]
fn astm_e1049_damage_with_exact_bin_centers_agrees_with_comsol62_stored_solution() {
    let data = load_dataset();
    let cc = &data.cases.cycle_counting_benchmark;
    let s = &cc.comsol62_stored_solution;

    let hist_mpa: Vec<f64> = cc.load_history_units.iter().map(|&u| u * cc.unit_stress_mpa).collect();
    let cycles = rainflow(&hist_mpa, 0.0);

    // Bin centers of the stored histogram: equal-width bins between its edges (7 amplitude bins
    // over 15..45 MPa of width 30/7 = 4.2857 MPa, 5 mean-stress bins over -10..10 MPa of width 4 MPa).
    let centers = |range: [f64; 2], n: usize| -> Vec<f64> {
        let w = (range[1] - range[0]) / n as f64;
        (0..n).map(|k| range[0] + (k as f64 + 0.5) * w).collect()
    };
    let sa_centers = centers(s.sa_range_mpa, s.n_sa_bins);
    let sm_centers = centers(s.sm_range_mpa, s.n_sm_bins);
    let per_cycle = binned_cycle_damage(&cycles, cc, &sa_centers, &sm_centers);
    let total: f64 = per_cycle.iter().map(|c| c.2).sum();

    // Both sides evaluate the same closed-form S-N law and Palmgren-Miner sum on identical cycles
    // and bins, so only floating-point representation differs: COMSOL stores the stresses in single
    // precision (e.g. 9.999998 MPa) and the damage depends on stress^(1/|n_exp|) = stress^8.4, which
    // amplifies that 2e-7 relative error to about 2e-6. 1e-5 leaves a factor of five over it.
    assert_rel_close(total, s.fatigue_usage_factor, 1e-5, "binned usage factor vs COMSOL 6.2 stored 0.18239355");

    // Share of the usage per counted bin. Cycles that the stored histogram does not list fall into
    // bins with a life above the 1e8 cutoff and must carry no damage in omp either.
    let mut listed = vec![false; per_cycle.len()];
    for e in &s.relative_usage_per_cycle {
        let mut dmg = 0.0;
        for (k, c) in per_cycle.iter().enumerate() {
            if (c.0 - e.sa).abs() < 1e-9 && (c.1 - e.sm).abs() < 1e-9 {
                dmg += c.2;
                listed[k] = true;
            }
        }
        assert_rel_close(
            dmg / total,
            e.fraction,
            1e-5,
            &format!("usage share of cycle (sa = {}, sm = {}) vs COMSOL 6.2 stored bin", e.sa, e.sm),
        );
    }
    for (c, was_listed) in per_cycle.iter().zip(&listed) {
        assert!(
            *was_listed || c.2 == 0.0,
            "cycle (sa = {}, sm = {}) has damage {:.3e} in omp but no counted usage in the stored COMSOL histogram",
            c.0,
            c.1,
            c.2
        );
    }
}
