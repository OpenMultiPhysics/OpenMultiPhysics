//! Physics validation tests for PINN ODE/PDE solving with Neumann/Robin/IC constraints
//! (`MlpPinn` + `PdeResidual` + `ConservationSpec::NeumannBc`) and end-to-end verification of
//! the four PINN surrogate optimization / Monte Carlo UQ demo models.
//!
//! Analytic references:
//! 1. Underdamped harmonic oscillator IVP:
//!    `u''(t) + 2*zeta*omega_n*u'(t) + omega_n^2*u(t) = 0` on `t in [0, 2.5]`
//!    with `omega_n = 2.0`, `zeta = 0.25`, `u(0) = 1`, `u'(0) = 0`:
//!    `omega_d = omega_n * sqrt(1 - zeta^2) = sqrt(3.75) ~= 1.9364916731`,
//!    `u(t) = exp(-zeta*omega_n*t) * (cos(omega_d*t) + (zeta/sqrt(1-zeta^2))*sin(omega_d*t))`.
//!    Source: Rao, *Mechanical Vibrations*, 6th ed., Sec. 2.6.2 (free vibration with viscous damping).
//! 2. 1D steady heat conduction with uniform generation and mixed Dirichlet/Neumann BCs:
//!    `T''(x) + 2 = 0` on `x in [0, 1]`, `T(0) = 0`, `T'(1) = 0`:
//!    integrating twice gives `T'(x) = 2*(1 - x)` and `T(x) = 2*x - x^2`, with peak `T(1) = 1`.
//!    Source: Incropera et al., *Fundamentals of Heat and Mass Transfer*, Sec. 3.5.1.

use crate::common::*;
use omp::opt::pinn::{Activation, ConservationSpec, MlpPinn, PdeResidual, PinnConfig};
use omp::opt::schema::{EvalStatus, SurrogateKind};
use omp::opt::{run_monte_carlo, run_optimization};

#[test]
fn mlp_pinn_solves_damped_harmonic_oscillator_ode() {
    let omega_n = 2.0_f64;
    let zeta = 0.25_f64;
    let t_end = 2.5_f64;

    let n_col = 40;
    let collocation: Vec<Vec<f64>> = (0..=n_col)
        .map(|i| vec![t_end * i as f64 / n_col as f64])
        .collect();
    let bc_x = vec![vec![0.0]];
    let bc_y = vec![1.0];
    let pde = PdeResidual::DampedOscillator { omega_n, zeta };
    let cons = ConservationSpec::NeumannBc {
        points: vec![vec![0.0]],
        normals: vec![vec![1.0]],
        targets: vec![0.0],
    };
    let cfg = PinnConfig {
        hidden: vec![24, 24],
        activation: Activation::Tanh,
        epochs: 800,
        lr: 5e-3,
        lbfgs_iters: 200,
        lambda_data: 1.0,
        lambda_pde: 10.0,
        lambda_bc: 5.0,
        lambda_cons: 5.0,
        seed: 7,
        residual_scale: None,
    };

    let pinn = MlpPinn::fit(
        1,
        &[],
        &[],
        &collocation,
        &bc_x,
        &bc_y,
        Some(&pde),
        Some(&cons),
        &cfg,
    )
    .expect("MlpPinn fit DampedOscillator");

    // Tolerance justification: 2x24 Tanh PINN trained with AdamW + L-BFGS-B on 41 collocation
    // points and soft IC penalties introduces ~O(1e-3 - 1e-2) approximation residual over 0.8 cycles.
    let pde_rmse = pinn.eval_pde_rmse(&collocation, &pde);
    assert!(
        pde_rmse < 0.05,
        "DampedOscillator PDE RMSE = {pde_rmse:.4e}, expected < 0.05"
    );

    let damp_root = (1.0 - zeta * zeta).sqrt();
    let omega_d = omega_n * damp_root;
    let n_eval = 50;
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for k in 0..=n_eval {
        let t = t_end * k as f64 / n_eval as f64;
        let u_pred = pinn.predict(&[t]);
        let u_exact = (-zeta * omega_n * t).exp()
            * ((omega_d * t).cos() + (zeta / damp_root) * (omega_d * t).sin());
        err_sq += (u_pred - u_exact).powi(2);
        ref_sq += u_exact.powi(2);
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();
    assert!(
        rel_l2 < 0.02,
        "DampedOscillator relative L2 error = {rel_l2:.4e}, expected < 0.02"
    );
}

#[test]
fn mlp_pinn_solves_mixed_dirichlet_neumann_conduction() {
    let n_col = 24;
    let collocation: Vec<Vec<f64>> = (0..=n_col)
        .map(|i| vec![i as f64 / n_col as f64])
        .collect();
    let bc_x = vec![vec![0.0]];
    let bc_y = vec![0.0];
    let pde = PdeResidual::SteadyHeat1D { q_over_k: 2.0 };
    let cons = ConservationSpec::NeumannBc {
        points: vec![vec![1.0]],
        normals: vec![vec![1.0]],
        targets: vec![0.0],
    };
    let cfg = PinnConfig {
        hidden: vec![24, 24],
        activation: Activation::Tanh,
        epochs: 800,
        lr: 5e-3,
        lbfgs_iters: 200,
        lambda_data: 1.0,
        lambda_pde: 10.0,
        lambda_bc: 5.0,
        lambda_cons: 5.0,
        seed: 42,
        residual_scale: None,
    };

    let pinn = MlpPinn::fit(
        1,
        &[],
        &[],
        &collocation,
        &bc_x,
        &bc_y,
        Some(&pde),
        Some(&cons),
        &cfg,
    )
    .expect("MlpPinn fit SteadyHeat1D mixed BC");

    // 21-point uniform grid on [0, 1] compared against exact T(x) = 2x - x^2;
    // tolerance < 0.01 reflects soft penalty + 2x24 Tanh PINN approximation error.
    let n_grid = 20;
    let mut sse = 0.0;
    for k in 0..=n_grid {
        let x = k as f64 / n_grid as f64;
        let t_pred = pinn.predict(&[x]);
        let t_exact = 2.0 * x - x * x;
        sse += (t_pred - t_exact).powi(2);
    }
    let l2_err = (sse / (n_grid + 1) as f64).sqrt();
    assert!(
        l2_err < 0.01,
        "Mixed BC SteadyHeat1D L2 error = {l2_err:.4e}, expected < 0.01"
    );

    // Adiabatic right boundary slope residual |T'(1)| < 0.02 (soft Neumann penalty tolerance).
    let slope_right = pinn.predict_grad(&[1.0])[0];
    assert!(
        slope_right.abs() < 0.02,
        "Mixed BC SteadyHeat1D T'(1) = {slope_right:.4e}, expected |T'(1)| < 0.02"
    );
}

#[test]
fn pinn_demo_models_validate_and_run_cleanly() {
    let opt_ids = [
        "pinn_heatsink_thermal_opt",
        "pinn_muffler_acoustic_opt",
        "pinn_rlc_filter_opt",
    ];
    let mc_id = "pinn_suspension_mc_uq";

    for id in opt_ids.iter().copied().chain(std::iter::once(mc_id)) {
        let proj = demo_id(id);
        let errors: Vec<String> = omp::validate::validate(&proj)
            .into_iter()
            .filter(|issue| issue.error)
            .map(|issue| issue.text(&proj))
            .collect();
        assert!(errors.is_empty(), "{id}: validation errors: {errors:?}");

        let q = omp::demos::layout_flow::quality(&proj);
        assert_eq!(q.overlap, 0, "{id}: layout box overlaps = {}", q.overlap);
        assert_eq!(q.line_box, 0, "{id}: layout lines through boxes = {}", q.line_box);
    }

    let cancel = AtomicBool::new(false);

    for id in opt_ids {
        let proj = demo_id(id);
        let res = run_optimization(&proj, &cancel, None)
            .unwrap_or_else(|e| panic!("{id}: run_optimization failed: {e}"));

        let n_ok = res
            .candidates
            .iter()
            .filter(|c| c.status == EvalStatus::Ok)
            .count();
        assert!(
            n_ok > 0,
            "{id}: expected > 0 succeeded evaluations, got 0 (total {})",
            res.candidates.len()
        );

        let n_feasible = res
            .candidates
            .iter()
            .filter(|c| c.status == EvalStatus::Ok && c.feasible)
            .count();
        assert!(
            n_feasible > 0,
            "{id}: expected > 0 feasible candidates, got 0"
        );

        if id == "pinn_heatsink_thermal_opt" {
            assert!(
                !res.pareto_indices.is_empty(),
                "{id}: expected non-empty Pareto front"
            );
            let mut min_area = f64::INFINITY;
            let mut min_temp = f64::INFINITY;
            for &pi in &res.pareto_indices {
                let c = &res.candidates[pi];
                assert!(c.status == EvalStatus::Ok && c.feasible, "{id}: Pareto candidate {pi} must be feasible");
                let area = c.objectives[0];
                let temp = c.objectives[1];
                assert!((0.04..=0.24).contains(&area), "{id}: Pareto area {area} m² out of [0.04, 0.24]");
                assert!((30.0..=85.0).contains(&temp), "{id}: Pareto temp {temp} °C out of [30, 85]");
                min_area = min_area.min(area);
                min_temp = min_temp.min(temp);
            }
            assert!(min_area < 0.20, "{id}: minimum feasible Pareto area {min_area} m² >= 0.20");
            assert!(min_temp < 70.0, "{id}: minimum feasible Pareto temp {min_temp} °C >= 70.0");
        } else {
            let bi = res.best_index.unwrap_or_else(|| panic!("{id}: expected best_index.is_some()"));
            let best = &res.candidates[bi];
            assert!(best.status == EvalStatus::Ok && best.feasible, "{id}: best candidate must be feasible");
            if id == "pinn_muffler_acoustic_opt" {
                // Analytic quarter-wave optimum at 300 Hz under 4.5 L cap is ~16 dB
                let tl = best.objectives[0];
                assert!((10.0..=20.0).contains(&tl), "{id}: best 300 Hz TL = {tl:.2} dB outside [10, 20] dB");
            } else if id == "pinn_rlc_filter_opt" {
                // Nominal Butterworth error is 19.3 dB^2; optimized feasible design improves toward 0 dB^2
                let err = best.objectives[0];
                assert!(err.is_finite() && (0.0..25.0).contains(&err), "{id}: best Butterworth error = {err:.3} dB² outside [0, 25)");
            }
        }

        let pinn_diags: Vec<_> = res
            .surrogate_diag
            .iter()
            .filter(|d| d.kind == SurrogateKind::MlpPinn)
            .collect();
        assert!(
            !pinn_diags.is_empty(),
            "{id}: expected MlpPinn entries in surrogate_diag, got {:?}",
            res.surrogate_diag
        );
        for d in pinn_diags {
            // In `pinn_rlc_filter_opt`, the demo runs only 14 DOE points in 3D (11 training
            // points per 5-fold CV split) on a heavily skewed squared-dB objective (0.03..1018 dB²,
            // skew ratio ~18) and a sharp resonant peaking corner; smooth outputs (all heatsink,
            // muffler, suspension UQ, and RLC stopband surrogates) must exceed Q² > 0.7.
            let (q2_min, nrmse_max) = if id == "pinn_rlc_filter_opt" {
                if d.output_name.contains("Butterworth") {
                    (0.15, 0.35)
                } else if d.output_name.contains("peaking") {
                    (-1.0, 0.45)
                } else {
                    (0.7, 0.35)
                }
            } else {
                (0.7, 0.35)
            };
            assert!(
                d.q2_loo.is_finite() && d.q2_loo > q2_min,
                "{id}: MlpPinn surrogate '{}' q2_loo = {:.4}, expected > {q2_min}",
                d.output_name,
                d.q2_loo
            );
            assert!(
                d.nrmse.is_finite() && d.nrmse >= 0.0 && d.nrmse < nrmse_max,
                "{id}: MlpPinn surrogate '{}' nrmse = {:.4}, expected in [0, {nrmse_max})",
                d.output_name,
                d.nrmse
            );
        }
    }

    let mc_proj = demo_id(mc_id);
    let mc_res = run_monte_carlo(&mc_proj, &cancel, None)
        .unwrap_or_else(|e| panic!("{mc_id}: run_monte_carlo failed: {e}"));

    assert_eq!(
        mc_res.samples_x.len(),
        512,
        "{mc_id}: expected 512 MC samples, got {}",
        mc_res.samples_x.len()
    );
    assert_eq!(
        mc_res.output_names.len(),
        3,
        "{mc_id}: expected 3 outputs, got {:?}",
        mc_res.output_names
    );
    assert_eq!(
        mc_res.stats.len(),
        3,
        "{mc_id}: expected 3 KpiStats entries, got {}",
        mc_res.stats.len()
    );

    let mc_pinn_diags: Vec<_> = mc_res
        .surrogate_diag
        .iter()
        .filter(|d| d.kind == SurrogateKind::MlpPinn)
        .collect();
    assert!(
        !mc_pinn_diags.is_empty(),
        "{mc_id}: expected MlpPinn entries in surrogate_diag, got {:?}",
        mc_res.surrogate_diag
    );
    for d in mc_pinn_diags {
        assert!(
            d.q2_loo.is_finite() && d.q2_loo > 0.7,
            "{mc_id}: MlpPinn surrogate '{}' q2_loo = {:.4}, expected > 0.7",
            d.output_name,
            d.q2_loo
        );
        assert!(
            d.nrmse.is_finite() && d.nrmse >= 0.0 && d.nrmse < 0.25,
            "{mc_id}: MlpPinn surrogate '{}' nrmse = {:.4}, expected in [0, 0.25)",
            d.output_name,
            d.nrmse
        );
    }

    for st in &mc_res.stats {
        assert_eq!(
            st.n, 512,
            "{mc_id}: KpiStats '{}' n = {}, expected 512",
            st.name, st.n
        );
        assert!(
            st.mean.is_finite() && st.std.is_finite() && st.std > 0.0,
            "{mc_id}: KpiStats '{}' invalid moments mean={}, std={}",
            st.name,
            st.mean,
            st.std
        );
        // Physical envelopes around the nominal quarter-car response (a_z ≈ 9.1 m/s², z_s ≈ 0.876 m, travel ≈ 0.108 m)
        match st.name.as_str() {
            "Peak vertical acceleration" => assert!(
                (6.0..=13.0).contains(&st.mean),
                "{mc_id}: mean peak accel {} m/s² outside [6, 13]",
                st.mean
            ),
            "Peak sprung height" => assert!(
                (0.84..=0.91).contains(&st.mean),
                "{mc_id}: mean peak sprung height {} m outside [0.84, 0.91]",
                st.mean
            ),
            "Suspension travel" => assert!(
                (0.07..=0.14).contains(&st.mean),
                "{mc_id}: mean suspension travel {} m outside [0.07, 0.14]",
                st.mean
            ),
            _ => {}
        }
        assert!(
            !st.sensitivities.is_empty(),
            "{mc_id}: KpiStats '{}' has empty Sobol sensitivities",
            st.name
        );
        for s in &st.sensitivities {
            assert!(
                s.sobol_first.is_finite() && s.sobol_total.is_finite(),
                "{mc_id}: KpiStats '{}' var '{}' non-finite Sobol ({}, {})",
                st.name,
                s.var_name,
                s.sobol_first,
                s.sobol_total
            );
            // Saltelli–Jansen finite-sample MC estimation uses two distinct estimators for S1 and ST;
            // on inactive/near-zero sensitivities, finite-sample variance can yield S1 > ST by ~0.01.
            assert!(
                0.0 <= s.sobol_first && s.sobol_first <= s.sobol_total + 0.02 && s.sobol_total <= 1.0,
                "{mc_id}: KpiStats '{}' var '{}' invalid Sobol bounds S1={} ST={}",
                st.name,
                s.var_name,
                s.sobol_first,
                s.sobol_total
            );
        }
        let s1_sum: f64 = st.sensitivities.iter().map(|s| s.sobol_first).sum();
        assert!(
            s1_sum.is_finite() && s1_sum > 0.0 && s1_sum <= 1.5,
            "{mc_id}: KpiStats '{}' sum(sobol_first) = {s1_sum:.4}, expected in (0.0, 1.5]",
            st.name
        );
    }
}
