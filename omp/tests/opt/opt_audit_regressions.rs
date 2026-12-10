//! Regression tests covering the P0/P1/P2 optimization, UQ, surrogate, PINN, and AD
//! audit fixes: sequence generators, derivative-free optimizers, result serialization, Bayesian optimization,
//! co-kriging, design of experiments, PINN training and Gaussian-process numerics.

use omp::model::Project;
use omp::opt::ad::Dual64;
use omp::opt::copula::{inv_cdf, norm_inv_cdf};
use omp::opt::engine::optimize_fn;
use omp::opt::gp::{GaussianProcess, MeanKind};
use omp::opt::local::{bobyqa, nelder_mead_box};
use omp::opt::pce::Pce;
use omp::opt::pinn::{Activation, ConservationSpec, MlpPinn, PdeResidual, PinnConfig};
use omp::opt::samplers::{SobolSeq, ccd_unit, sample_doe};
use omp::opt::schema::{
    Candidate, DesignVar, Distribution, DoeSampler, EvalStatus, McSettings, MonteCarloResult,
    Objective, OptGoal, OptMethod, OptSettings, OptSetup, OptimizationResult, SurrogateKind,
    UncertainVar, VarKind,
};
use omp::opt::surrogate::CoKriging;
use omp::run::{load_file_full, save_file_full};
use std::f64::consts::PI;

#[test]
fn sobol_gray_code_and_skip() {
    let pts = SobolSeq::new(2, false, 0).draw(4);
    let expected = vec![
        vec![0.0, 0.0],
        vec![0.5, 0.5],
        vec![0.75, 0.25],
        vec![0.25, 0.75],
    ];
    assert_eq!(pts, expected, "unscrambled 2D Sobol Gray-code sequence mismatch");

    let mut skipped = SobolSeq::new(2, false, 0);
    skipped.skip(2);
    let tail = skipped.draw(2);
    assert_eq!(tail, pts[2..], "SobolSeq::skip(2) must match draw(4)[2..]");
}

#[test]
fn nelder_mead_small_budget_terminates() {
    let d = 4;
    let x0 = vec![0.4; d];
    let lo = vec![0.0; d];
    let hi = vec![1.0; d];
    let res = nelder_mead_box(&x0, &lo, &hi, 3, 1e-8, &mut |x| {
        x.iter().map(|&v| v * v).sum()
    });
    assert!(res.evals <= 3, "Nelder-Mead evals = {}, expected <= 3", res.evals);
    assert!(res.f.is_finite(), "Nelder-Mead returned non-finite f = {}", res.f);
    assert_eq!(res.x.len(), d);

    // BOBYQA fallback to Nelder-Mead when max_evals <= 2d + 3 must also terminate within budget.
    let bob = bobyqa(&x0, &lo, &hi, 3, 0.2, 1e-6, &mut |x| {
        x.iter().map(|&v| v * v).sum()
    });
    assert!(bob.evals <= 3, "BOBYQA fallback evals = {}, expected <= 3", bob.evals);
    assert!(bob.f.is_finite(), "BOBYQA fallback returned non-finite f = {}", bob.f);
}

#[test]
fn bobyqa_3d_rosenbrock_no_nan() {
    let x0 = [0.25, 0.25, 0.25];
    let lo = [0.0, 0.0, 0.0];
    let hi = [1.0, 1.0, 1.0];
    let res = bobyqa(&x0, &lo, &hi, 250, 0.2, 1e-6, &mut |u| {
        assert!(
            u.iter().all(|v| v.is_finite()),
            "BOBYQA evaluated non-finite design: {u:?}"
        );
        // Scale u in [0, 1]^3 -> x in [-2, 2]^3 (optimum x* = (1, 1, 1) at u* = (0.75, 0.75, 0.75))
        let x = [-2.0 + 4.0 * u[0], -2.0 + 4.0 * u[1], -2.0 + 4.0 * u[2]];
        let mut f = 0.0;
        for i in 0..2 {
            let t1 = x[i + 1] - x[i] * x[i];
            let t2 = 1.0 - x[i];
            f += 100.0 * t1 * t1 + t2 * t2;
        }
        f
    });
    assert!(res.evals <= 250, "BOBYQA exceeded max_evals: {}", res.evals);
    assert!(
        res.f < 1e-4,
        "3D Rosenbrock BOBYQA best f = {:.4e}, expected < 1e-4 (evals = {})",
        res.f,
        res.evals
    );
}

#[test]
fn results_round_trip_with_nan_and_inf() {
    struct TempCleanup(std::path::PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let path = std::env::temp_dir().join(format!(
        "omp_opt_audit_nan_roundtrip_{}.ompr",
        std::process::id()
    ));
    let _cleanup = TempCleanup(path.clone());

    let project = Project::default();
    let opt_res = OptimizationResult {
        var_names: vec!["x".into()],
        obj_names: vec!["f".into()],
        con_names: vec!["g".into()],
        method_used: "BayesianOpt".into(),
        candidates: vec![
            Candidate {
                id: 0,
                params: vec![0.5],
                objectives: vec![1.25],
                constraints: vec![-0.1],
                feasible: true,
                max_violation: 0.0,
                status: EvalStatus::Ok,
                verified: true,
                wall_time: 0.01,
                pred_std: vec![0.02],
            },
            Candidate {
                id: 1,
                params: vec![0.9],
                objectives: vec![f64::NAN],
                constraints: vec![f64::NAN],
                feasible: false,
                max_violation: f64::INFINITY,
                status: EvalStatus::Failed("solver diverged".into()),
                verified: true,
                wall_time: f64::NAN,
                pred_std: vec![f64::NAN],
            },
        ],
        best_index: Some(0),
        convergence: vec![(0, 1.25), (1, f64::NAN)],
        wall_time: 0.02,
        ..Default::default()
    };

    let mc_res = MonteCarloResult {
        var_names: vec!["u".into()],
        samples_x: vec![vec![1.0], vec![2.0]],
        output_names: vec!["y".into()],
        samples_y: vec![vec![3.5], vec![f64::NAN]],
        n_feasible: 1,
        n_failed: 1,
        pf: 0.0,
        pf_ci95: [0.0, 0.7935],
        reliability_beta: f64::INFINITY,
        pf_pessimistic: Some(0.5),
        wall_time: 0.03,
        ..Default::default()
    };

    save_file_full(&path, &project, None, Some(&opt_res), Some(&mc_res))
        .expect("save_file_full with NaN/Inf results");
    let (loaded_proj, loaded_cases, loaded_opt, loaded_mc) =
        load_file_full(&path).expect("load_file_full with NaN/Inf results");

    assert_eq!(loaded_proj.name, project.name);
    assert!(loaded_cases.is_empty());

    let loaded_opt = loaded_opt.expect("OptimizationResult present");
    assert_eq!(loaded_opt.candidates.len(), 2);
    assert_eq!(loaded_opt.candidates[0].status, EvalStatus::Ok);
    assert_eq!(
        loaded_opt.candidates[1].status,
        EvalStatus::Failed("solver diverged".into())
    );
    assert!(loaded_opt.candidates[1].objectives[0].is_nan());
    assert!(loaded_opt.candidates[1].constraints[0].is_nan());
    assert!(loaded_opt.candidates[1].max_violation.is_nan());
    assert!(loaded_opt.candidates[1].wall_time.is_nan());
    assert!(loaded_opt.candidates[1].pred_std[0].is_nan());
    assert!(loaded_opt.convergence[1].1.is_nan());

    let loaded_mc = loaded_mc.expect("MonteCarloResult present");
    assert_eq!(loaded_mc.samples_y.len(), 2);
    assert!((loaded_mc.samples_y[0][0] - 3.5).abs() < 1e-12);
    assert!(loaded_mc.samples_y[1][0].is_nan());
    assert!(loaded_mc.reliability_beta.is_nan());
    assert_eq!(loaded_mc.pf_pessimistic, Some(0.5));
}

#[test]
fn bo_single_objective_weight_invariance() {
    let make_setup = |weight: f64| OptSetup {
        vars: vec![
            DesignVar {
                param: "x0".into(),
                kind: VarKind::Continuous {
                    lo: 0.0,
                    hi: 1.0,
                    log_scale: false,
                },
                unit: String::new(),
                initial: None,
            },
            DesignVar {
                param: "x1".into(),
                kind: VarKind::Continuous {
                    lo: 0.0,
                    hi: 1.0,
                    log_scale: false,
                },
                unit: String::new(),
                initial: None,
            },
        ],
        objectives: vec![Objective {
            name: "f".into(),
            expr: "f".into(),
            goal: OptGoal::Minimize,
            weight,
            unit: String::new(),
        }],
        constraints: vec![],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 20,
            seed: 42,
            deterministic: true,
            ..Default::default()
        },
    };

    let f_eval = |x: &[f64]| -> Result<(Vec<f64>, Vec<f64>), String> {
        let v = (x[0] - 0.31).powi(2) + 1.5 * (x[1] - 0.73).powi(2) + 0.1 * x[0] * x[1];
        Ok((vec![v], vec![]))
    };

    let res1 = optimize_fn(&make_setup(1.0), f_eval).expect("BO weight 1.0");
    let res2 = optimize_fn(&make_setup(2.0), f_eval).expect("BO weight 2.0");

    assert_eq!(res1.candidates.len(), res2.candidates.len());
    assert_eq!(res1.best_index, res2.best_index);
    for (i, (c1, c2)) in res1.candidates.iter().zip(res2.candidates.iter()).enumerate() {
        for j in 0..2 {
            assert!(
                (c1.params[j] - c2.params[j]).abs() < 1e-12,
                "candidate {i} param[{j}] differs: {} vs {}",
                c1.params[j],
                c2.params[j]
            );
        }
        assert!(
            (c1.objectives[0] - c2.objectives[0]).abs() < 1e-12,
            "candidate {i} objective differs: {} vs {}",
            c1.objectives[0],
            c2.objectives[0]
        );
    }
}

#[test]
fn cokriging_rho_jacobian_unbiased() {
    let f_low = |x: f64| -> f64 { (2.0 * PI * x).sin() + 0.5 * x * x };
    let f_high = |x: f64| -> f64 { f_low(x) + 0.3 * (25.0 * x).sin() };

    let x_low: Vec<Vec<f64>> = (0..21).map(|i| vec![i as f64 / 20.0]).collect();
    let y_low: Vec<f64> = x_low.iter().map(|x| f_low(x[0])).collect();
    let x_high: Vec<Vec<f64>> = (0..8).map(|i| vec![i as f64 / 7.0]).collect();
    let y_high: Vec<f64> = x_high.iter().map(|x| f_high(x[0])).collect();

    let ck = CoKriging::fit(&x_low, &y_low, &x_high, &y_high, 42)
        .expect("CoKriging::fit with Jacobian LML scaling");
    assert!(
        (ck.rho - 1.0).abs() < 0.25,
        "CoKriging rho = {:.4}, expected within 0.25 of true 1.0",
        ck.rho
    );
}

#[test]
fn ccd_truncation_and_res5_for_8d() {
    // 1. Truncated CCD (d = 4, n = 20 < 25) must return exact count n and keep all 8 axial + 1 center points.
    let pts_20 = sample_doe(DoeSampler::Ccd, 20, 4, 42);
    assert_eq!(pts_20.len(), 20, "truncated CCD must return exactly n = 20 points");
    let has_pt = |target: &[f64]| -> bool {
        pts_20
            .iter()
            .any(|p| p.iter().zip(target.iter()).all(|(&a, &b)| (a - b).abs() < 1e-12))
    };
    assert!(has_pt(&[0.5; 4]), "truncated CCD dropped center point");
    for j in 0..4 {
        let mut lo_ax = vec![0.5; 4];
        let mut hi_ax = vec![0.5; 4];
        lo_ax[j] = 0.0;
        hi_ax[j] = 1.0;
        assert!(has_pt(&lo_ax), "truncated CCD dropped low axial point on dim {j}");
        assert!(has_pt(&hi_ax), "truncated CCD dropped high axial point on dim {j}");
    }

    // Small-budget CCD fallback (n < 2d + 1) must never exceed n.
    let pts_5 = sample_doe(DoeSampler::Ccd, 5, 4, 42);
    assert_eq!(pts_5.len(), 5, "CCD fallback for n < 2d+1 must return n points");

    // 2. 8D CCD uses 64-run 2^{8-2} Resolution V fractional factorial: no 3-letter defining words
    // (no triple of columns has constant sign product across the 64 factorial runs).
    let ccd8 = ccd_unit(8);
    assert_eq!(ccd8.len(), 64 + 16 + 1, "ccd_unit(8) size mismatch");
    let signs: Vec<Vec<i32>> = ccd8[..64]
        .iter()
        .map(|p| p.iter().map(|&v| if v > 0.5 { 1 } else { -1 }).collect())
        .collect();
    for a in 0..8 {
        for b in (a + 1)..8 {
            for c in (b + 1)..8 {
                let sum3: i32 = signs.iter().map(|r| r[a] * r[b] * r[c]).sum();
                assert_ne!(
                    sum3.abs(),
                    64,
                    "ccd_unit(8) has 3-letter defining word among columns ({a}, {b}, {c})"
                );
            }
        }
    }
}

#[test]
fn pinn_small_scale_and_cv() {
    // 1. Small-scale (1e-5) data fit with 5-fold CV
    let mut x_data = Vec::with_capacity(25);
    let mut y_data = Vec::with_capacity(25);
    for i in 0..5 {
        for j in 0..5 {
            let x0 = i as f64 / 4.0;
            let x1 = j as f64 / 4.0;
            x_data.push(vec![x0, x1]);
            y_data.push(1e-5 * ((3.0 * x0).sin() + x1 * x1));
        }
    }
    let cfg_data = PinnConfig::default();
    let pinn_data =
        MlpPinn::fit_data(&x_data, &y_data, &cfg_data).expect("MlpPinn::fit_data small scale");
    assert_eq!(pinn_data.cv_folds, 5, "expected 5-fold CV for n = 25");
    assert!(
        pinn_data.nrmse_fit < 0.05,
        "small-scale PINN nrmse_fit = {:.4}, expected < 0.05",
        pinn_data.nrmse_fit
    );
    assert!(
        pinn_data.q2_fit > 0.95,
        "small-scale PINN CV q2_fit = {:.4}, expected > 0.95",
        pinn_data.q2_fit
    );

    // 2. Stiff DampedOscillator (omega_n = 100.0) with automatic PDE nondimensionalization
    let omega_n = 100.0_f64;
    let zeta = 0.25_f64;
    let t_end = 0.05_f64; // omega_n * t_end = 5.0 (~0.8 damped cycles)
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
    let cfg_ode = PinnConfig {
        hidden: vec![24, 24],
        activation: Activation::Tanh,
        epochs: 800,
        lr: 5e-3,
        lbfgs_iters: 200,
        lambda_data: 1.0,
        lambda_pde: 1.0,
        lambda_bc: 25.0,
        lambda_cons: 15.0,
        seed: 7,
        residual_scale: None,
    };
    let pinn_ode = MlpPinn::fit(
        1,
        &[],
        &[],
        &collocation,
        &bc_x,
        &bc_y,
        Some(&pde),
        Some(&cons),
        &cfg_ode,
    )
    .expect("MlpPinn fit stiff DampedOscillator");

    let damp_root = (1.0 - zeta * zeta).sqrt();
    let omega_d = omega_n * damp_root;
    let n_eval = 50;
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for k in 0..=n_eval {
        let t = t_end * k as f64 / n_eval as f64;
        let u_pred = pinn_ode.predict(&[t]);
        let u_exact = (-zeta * omega_n * t).exp()
            * ((omega_d * t).cos() + (zeta / damp_root) * (omega_d * t).sin());
        err_sq += (u_pred - u_exact).powi(2);
        ref_sq += u_exact.powi(2);
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();
    assert!(
        rel_l2 < 0.02,
        "stiff DampedOscillator (omega_n = 100) rel L2 error = {rel_l2:.4e}, expected < 0.02"
    );
}

#[test]
fn gp_cholesky_nonneg_var_and_grad() {
    let f = |x: &[f64]| -> f64 {
        (x[0] - 0.4).powi(2) + 0.5 * (x[1] - 0.6).powi(2) + 0.2 * x[0] * x[1]
    };
    let x_train = sample_doe(DoeSampler::MaximinLhs, 50, 2, 42);
    let y_train: Vec<f64> = x_train.iter().map(|x| f(x)).collect();
    let y_mean = y_train.iter().sum::<f64>() / y_train.len() as f64;
    let y_std = (y_train
        .iter()
        .map(|&v| (v - y_mean).powi(2))
        .sum::<f64>()
        / y_train.len() as f64)
        .sqrt();

    let gp = GaussianProcess::fit(&x_train, &y_train, MeanKind::Universal, 4, 42)
        .expect("GaussianProcess::fit 2D quadratic");

    // Cholesky + QR predictive std must stay finite, strictly positive, and well above the legacy
    // negative-variance clamp floor (1e-9 * y_std) across the domain.
    let mut best_probe = [0.5, 0.5];
    let mut best_min_dist = -1.0_f64;
    for i in 0..15 {
        for j in 0..15 {
            let pt = [i as f64 / 14.0, j as f64 / 14.0];
            let min_d = x_train
                .iter()
                .map(|xt| ((pt[0] - xt[0]).powi(2) + (pt[1] - xt[1]).powi(2)).sqrt())
                .fold(f64::INFINITY, f64::min);
            if min_d > best_min_dist {
                best_min_dist = min_d;
                best_probe = pt;
            }
            let (mu, std) = gp.predict(&pt);
            assert!(mu.is_finite(), "GP predict mean non-finite at {pt:?}");
            assert!(
                std.is_finite() && std > 1e-8 * y_std,
                "GP std = {std:.3e} at {pt:?} (min_d = {min_d:.3e}, y_std = {y_std:.3e}) collapsed or clamped"
            );
        }
    }

    // Fused predict_with_grad matches predict() and central finite differences for mean and std.
    let (mu, std, dmu, dstd) = gp.predict_with_grad(&best_probe);
    let (mu_p, std_p) = gp.predict(&best_probe);
    assert!((mu - mu_p).abs() < 1e-12);
    assert!((std - std_p).abs() < 1e-12);
    let h = 1e-6;
    for dim in 0..2 {
        let mut xp = best_probe;
        let mut xm = best_probe;
        xp[dim] += h;
        xm[dim] -= h;
        let (mup, stdp) = gp.predict(&xp);
        let (mum, stdm) = gp.predict(&xm);
        let dmu_fd = (mup - mum) / (2.0 * h);
        let dstd_fd = (stdp - stdm) / (2.0 * h);
        assert!(
            (dmu[dim] - dmu_fd).abs() <= 1e-6 * dmu[dim].abs().max(1.0),
            "GP dmu[{dim}] = {}, FD = {dmu_fd}",
            dmu[dim]
        );
        assert!(
            (dstd[dim] - dstd_fd).abs() <= 1e-5 * dstd[dim].abs().max(1.0),
            "GP dstd[{dim}] = {}, FD = {dstd_fd}",
            dstd[dim]
        );
    }

    // Kriging Believer update_believer preserves mean when y_believed = predict(x_new).0, reduces
    // uncertainty at x_new, and agrees with warm-started full refit on the smooth quadratic.
    let (y_believed, std_before) = gp.predict(&best_probe);
    let gp_bel = gp
        .update_believer(&best_probe, y_believed)
        .expect("update_believer");
    let (mu_after, std_after) = gp_bel.predict(&best_probe);
    assert!(
        (mu_after - y_believed).abs() < 1e-10,
        "believer mean shifted at x_new: {mu_after} vs {y_believed}"
    );
    assert!(
        std_after < std_before,
        "believer did not reduce std at x_new: before = {std_before}, after = {std_after}"
    );

    let mut x_aug = x_train;
    let mut y_aug = y_train;
    x_aug.push(best_probe.to_vec());
    y_aug.push(y_believed);
    let gp_warm = GaussianProcess::fit_warm(
        &x_aug,
        &y_aug,
        MeanKind::Universal,
        2,
        42,
        Some(&gp.theta()),
    )
    .expect("GaussianProcess::fit_warm");
    let test_pt = [0.37, 0.61];
    let (mu_bel_t, std_bel_t) = gp_bel.predict(&test_pt);
    let (mu_warm_t, std_warm_t) = gp_warm.predict(&test_pt);
    assert!(
        (mu_bel_t - mu_warm_t).abs() < 1e-3,
        "update_believer vs fit_warm mean mismatch: {mu_bel_t} vs {mu_warm_t}"
    );
    assert!(
        (std_bel_t - std_warm_t).abs() < 5e-3,
        "update_believer vs fit_warm std mismatch: {std_bel_t} vs {std_warm_t}"
    );
}

#[test]
fn uq_and_ad_regressions() {
    // 1. McSettings serde default surrogate_kind matches McSettings::default() == SurrogateKind::Pce
    let mc_cfg: McSettings = serde_json::from_str("{}").expect("deserialize empty McSettings");
    assert_eq!(mc_cfg.surrogate_kind, SurrogateKind::Pce);
    assert_eq!(McSettings::default().surrogate_kind, SurrogateKind::Pce);

    // 2. Extreme-tail TruncatedNormal survival formulation (>= 8 sigma)
    assert!(norm_inv_cdf(0.5).abs() < 1e-15);
    let tn_med = inv_cdf(
        &Distribution::TruncatedNormal {
            mean: 0.0,
            std: 1.0,
            lo: 8.0,
            hi: 1e9,
        },
        0.5,
    );
    assert!(
        (tn_med - 8.085).abs() < 0.01,
        "TruncatedNormal(0, 1, [8, 1e9]) median = {tn_med:.6}, expected ~8.085"
    );

    // 3. Exact discrete Stieltjes orthonormal basis for Empirical marginals in PCE
    //    (true E[X^2] = (1+4+9+16+25)/5 = 11.0, Var[X^2] = 374/5 = 74.8)
    let emp_dist = Distribution::Empirical {
        values: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        weights: vec![],
    };
    let emp_vars = vec![UncertainVar {
        param: "x".into(),
        unit: String::new(),
        dist: emp_dist.clone(),
    }];
    let u_pts = SobolSeq::new(1, true, 42).draw(128);
    let xs: Vec<Vec<f64>> = u_pts
        .iter()
        .map(|u| vec![inv_cdf(&emp_dist, u[0])])
        .collect();
    let ys: Vec<f64> = xs.iter().map(|x| x[0] * x[0]).collect();
    let pce = Pce::fit(&xs, &ys, Some(&emp_vars), None, 3, 1.0)
        .expect("Empirical PCE fit");
    let (pce_mean, pce_var) = pce.moments();
    assert!(
        (pce_mean - 11.0).abs() < 1e-4,
        "Empirical {{1..5}} PCE mean on y = x^2 was {pce_mean:.8}, expected 11.0"
    );
    assert!(
        (pce_var - 74.8).abs() < 1e-4,
        "Empirical {{1..5}} PCE variance on y = x^2 was {pce_var:.8}, expected 74.8"
    );

    // Weighted empirical distribution with max_degree > M - 1 (3 atoms -> effective max degree 2):
    // X in {0, 2, 10} with weights {0.5, 0.3, 0.2} => E[X^2] = 0.3*4 + 0.2*100 = 21.2
    let w_dist = Distribution::Empirical {
        values: vec![0.0, 2.0, 10.0],
        weights: vec![0.5, 0.3, 0.2],
    };
    let w_vars = vec![UncertainVar {
        param: "x".into(),
        unit: String::new(),
        dist: w_dist.clone(),
    }];
    let w_xs: Vec<Vec<f64>> = u_pts.iter().map(|u| vec![inv_cdf(&w_dist, u[0])]).collect();
    let w_ys: Vec<f64> = w_xs.iter().map(|x| x[0] * x[0]).collect();
    let w_pce = Pce::fit(&w_xs, &w_ys, Some(&w_vars), None, 4, 1.0)
        .expect("Weighted empirical PCE fit");
    let (w_mean, _) = w_pce.moments();
    assert!(
        (w_mean - 21.2).abs() < 1e-4,
        "Weighted empirical PCE mean on y = x^2 was {w_mean:.8}, expected 21.2"
    );

    // 4. Dual64 scalar multiplication at infinite derivative & powi(i32::MIN) without signed overflow
    let rec_mul = Dual64::<1>::from_var(0.0, 0).recip() * 2.0;
    assert_eq!(rec_mul.val, f64::INFINITY);
    assert_eq!(rec_mul.grad[0], f64::NEG_INFINITY);

    let p_pos = Dual64::<1>::from_var(1.0, 0).powi(i32::MIN);
    assert!((p_pos.val - 1.0).abs() < 1e-12);
    assert!((p_pos.grad[0] - (i32::MIN as f64)).abs() < 1e-6);

    let p_neg = Dual64::<1>::from_var(-1.0, 0).powi(i32::MIN);
    assert!((p_neg.val - 1.0).abs() < 1e-12);
    assert!((p_neg.grad[0] - (-(i32::MIN as f64))).abs() < 1e-6);
}
