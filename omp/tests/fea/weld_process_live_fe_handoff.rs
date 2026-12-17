//! J28 live two-way `weld_process` -> Chrono thermo-elastic FE part handoff test.
//!
//! Wires a moving Goldak double-ellipsoid `weld_process` directly onto a cantilevered
//! `Thermo-elastic (multiphysics)` Hex8 steel plate (`fe_solid`, 100 × 50 × 8 mm, fixed at x = 0,
//! free at x = 100 mm, adiabatic boundaries) in a live Transient study.
//!
//! Verifies:
//! 1. Zero validation errors and live (non-import-only) coupling classification.
//! 2. First-Law thermal energy conservation: FE stored thermal energy $\sum \rho c_p V_i (T_i - T_0)$
//!    matches the cumulative effective Goldak heat input $\int_0^t \eta P(\tau)\,d\tau$.
//! 3. Live thermo-elastic weld distortion: through-thickness thermal gradient from top-surface
//!    Goldak heating produces measurable out-of-plane bowing distortion ($u_z$) on the FE plate,
//!    vanishing cleanly when $\alpha = 0$ (confirming real-time $\varepsilon_{\text{th}} = \alpha(T - T_0)$
//!    coupling inside Chrono FEA).
//! 4. Step-halving convergence (`dt = 0.2 s` vs `dt = 0.1 s`).

use crate::common::*;

fn build_live_weld_fe_model(dt: f64, alpha: f64) -> Project {
    let (lx, ly, lz) = (0.10, 0.05, 0.008);
    let mut bld = B::new("weld_process_live_fe", "");
    let plate = bld.add(
        "fe_solid",
        "WeldPlate",
        240.0,
        120.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.005)),
            ("min_size", n(0.004)),
            ("E", n(2.0e11)),
            ("nu", n(0.30)),
            ("rho", n(7850.0)),
            ("k", n(45.0)),
            ("cp", n(465.0)),
            ("alpha", n(alpha)),
            ("T0", n(293.15)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        plate,
        solid_box(
            [0.0, 0.0, 0.0],
            [lx, ly, lz],
            vec![
                plane_area("clamp_x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("free_end", [lx, 0.0, 0.0], [1.0, 0.0, 0.0]),
                all_area("plate"),
            ],
        ),
    );
    bld.fix(plate, "clamp_x0", 80.0, 120.0);

    let weld = bld.add(
        "weld_process",
        "WeldTorch",
        420.0,
        120.0,
        &[
            ("heat_model", ch("Goldak double-ellipsoid")),
            ("power", n(1500.0)),
            ("eta", n(0.80)),
            ("speed", n(0.025)),
            ("a", n(0.008)),
            ("b", n(0.004)),
            ("c_f", n(0.006)),
            ("c_r", n(0.012)),
            ("f_f", n(0.6)),
            ("t_init", n(293.15)),
            ("arc_dropout", b(false)),
        ],
    );
    bld.con(plate, "plate", weld, "part");

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 2.0;
    s.dt = dt;
    s.out_dt = dt;
    bld.p
}

#[test]
fn weld_process_live_fe_goldak_energy_bowing_and_step_halving() {
    let p_coarse = build_live_weld_fe_model(0.2, 1.2e-5);
    let issues = omp::validate::validate(&p_coarse);
    let errs: Vec<_> = issues.iter().filter(|x| x.error).collect();
    assert!(errs.is_empty(), "live weld_process FE model should validate cleanly, got errors: {errs:?}");
    assert!(
        p_coarse.connections.iter().all(|c| !omp::validate::is_import_only_connection(&p_coarse, c)),
        "live weld_process FE connections must not be classified as import-only"
    );

    let r_coarse = run(&p_coarse, 0);
    let r_fine = run(&build_live_weld_fe_model(0.1, 1.2e-5), 0);
    let r_zero_cte = run(&build_live_weld_fe_model(0.2, 0.0), 0);

    // 1. Goldak heat input matches FE stored thermal energy rise (adiabatic plate)
    let q_in = last(&r_fine, "WeldTorch", "cumulative heat input");
    let e_th_fine = last(&r_fine, "WeldTorch", "thermal energy");
    let t_max_fine = last(&r_fine, "WeldTorch", "T_max");
    let t_mean_fine = last(&r_fine, "WeldTorch", "T_mean");
    let expected_q = 0.80 * 1500.0 * 2.0; // 2400 J
    assert_rel_close(q_in, expected_q, 1e-4, "cumulative effective Goldak heat input");
    assert_rel_close(e_th_fine, q_in, 0.10, "FE stored thermal energy vs Goldak heat input");
    assert!(t_max_fine > 380.0, "expected strong localized Goldak peak temperature, got {t_max_fine} K");
    assert!(
        t_mean_fine > 305.0 && t_mean_fine < 315.0,
        "expected mean plate temperature ~309.6 K, got {t_mean_fine} K"
    );
    // Live torch advances along the x seam
    let x_torch = channel(&r_fine, "WeldTorch", "torch_x");
    assert!(*x_torch.last().unwrap() > x_torch[0] + 0.04, "torch_x did not advance along plate");

    // 2. Through-thickness thermal gradient causes measurable out-of-plane bowing distortion on FE plate
    let bow_fine = last(&r_fine, "WeldTorch", "bowing_z");
    let disp_fine = last(&r_fine, "WeldTorch", "max_distortion");
    let uz_tip = last(&r_fine, "WeldPlate", "free_end mean displacement z");
    let bow_zero_cte = last(&r_zero_cte, "WeldTorch", "bowing_z");
    assert!(bow_fine > 1.0e-5, "expected measurable out-of-plane bowing distortion, got {bow_fine:.3e} m");
    assert!(disp_fine >= bow_fine, "max_distortion ({disp_fine:.3e}) must be >= bowing_z ({bow_fine:.3e})");
    assert!(
        uz_tip.abs() > 5.0e-6,
        "expected measurable free-end out-of-plane bowing on FE plate, got u_z = {uz_tip:.3e} m"
    );
    assert!(
        bow_zero_cte < 1.0e-9,
        "zero-CTE control plate should have negligible thermal bowing, got {bow_zero_cte:.3e} m"
    );

    // 3. Step-halving convergence (dt = 0.2 s vs dt = 0.1 s)
    let t_mean_coarse = last(&r_coarse, "WeldTorch", "T_mean");
    let e_th_coarse = last(&r_coarse, "WeldTorch", "thermal energy");
    let bow_coarse = last(&r_coarse, "WeldTorch", "bowing_z");
    assert_rel_close(t_mean_coarse, t_mean_fine, 0.01, "step-halving FE mean temperature");
    assert_rel_close(e_th_coarse, e_th_fine, 0.05, "step-halving FE thermal energy");
    assert_rel_close(bow_coarse, bow_fine, 0.10, "step-halving FE bowing distortion");
}
