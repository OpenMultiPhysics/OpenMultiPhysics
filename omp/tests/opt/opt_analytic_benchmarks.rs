//! Analytic optimization benchmarks verifying single-objective, constrained, derivative-free,
//! quasi-Newton, and multi-objective solvers against exact closed-form minima and Pareto fronts.
//!
//! References:
//! - Branin-Hoo (Dixon & Szegő 1978): f* = 0.39788735772973816 at (-π, 12.275), (π, 2.275), (9.42478, 2.475).
//! - Rosenbrock (Rosenbrock 1960): f* = 0 at x* = (1, ..., 1).
//! - Quadratic with linear inequality (KKT): min x1^2 + x2^2 s.t. x1 + x2 >= 2 => f* = 2 at (1, 1).
//! - ZDT1 (Zitzler, Deb & Thiele 2000): Pareto front f2 = 1 - sqrt(f1), f1 in [0, 1]; exact dominated
//!   hypervolume w.r.t. (1.1, 1.1) is 1.1 * 0.1 + integral_0^1 (1.1 - (1 - sqrt(x))) dx = 1.21 - 1/3 = 0.876667.

use omp::opt::engine::optimize_fn;
use omp::opt::lbfgsb::{LbfgsbConfig, minimize_box};
use omp::opt::nsga2::hypervolume;
use omp::opt::schema::{DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind};
use std::f64::consts::PI;

fn branin_hoo(x: &[f64]) -> f64 {
    let (x1, x2) = (x[0], x[1]);
    let b = 5.1 / (4.0 * PI * PI);
    let c = 5.0 / PI;
    let t = 1.0 / (8.0 * PI);
    let term = x2 - b * x1 * x1 + c * x1 - 6.0;
    term * term + 10.0 * (1.0 - t) * x1.cos() + 10.0
}

fn rosenbrock_val_and_grad(x: &[f64]) -> (f64, Vec<f64>) {
    let d = x.len();
    let mut f = 0.0;
    let mut g = vec![0.0; d];
    for i in 0..(d - 1) {
        let t1 = x[i + 1] - x[i] * x[i];
        let t2 = 1.0 - x[i];
        f += 100.0 * t1 * t1 + t2 * t2;
        g[i] += -400.0 * x[i] * t1 - 2.0 * t2;
        g[i + 1] += 200.0 * t1;
    }
    (f, g)
}

fn rosenbrock(x: &[f64]) -> f64 {
    rosenbrock_val_and_grad(x).0
}

fn cont_var(name: &str, lo: f64, hi: f64, initial: Option<f64>) -> DesignVar {
    DesignVar {
        param: name.into(),
        kind: VarKind::Continuous { lo, hi, log_scale: false },
        unit: String::new(),
        initial,
    }
}

fn min_obj(name: &str) -> Objective {
    Objective { name: name.into(), expr: name.into(), goal: OptGoal::Minimize, weight: 1.0, unit: String::new() }
}

#[test]
fn branin_hoo_bo_and_cmaes() {
    // Exact global minimum (Dixon & Szegő 1978): a = 1, b = 5.1/(4 pi^2), c = 5/pi, r = 6, s = 10, t = 1/(8 pi)
    let f_star = 0.397_887_357_729_738_16;
    let vars = vec![cont_var("x1", -5.0, 10.0, None), cont_var("x2", 0.0, 15.0, None)];

    // Bayesian Optimization (45 evals = 12 DOE + 33 LogEI BO steps)
    let bo_setup = OptSetup {
        vars: vars.clone(),
        objectives: vec![min_obj("branin")],
        constraints: vec![],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 12,
            max_evals: 45,
            seed: 42,
            ..Default::default()
        },
    };
    let bo_res = optimize_fn(&bo_setup, |x| Ok((vec![branin_hoo(x)], vec![]))).unwrap();
    let bo_best = &bo_res.candidates[bo_res.best_index.expect("BO best candidate")];
    let bo_err = (bo_best.objectives[0] - f_star).abs();
    // 45 evaluations with GP surrogate typically achieve < 1e-3; 0.01 allows surrogate finite-sample variance
    assert!(bo_err < 0.01, "Branin BO best f = {}, exact f* = {f_star}, err = {bo_err}", bo_best.objectives[0]);

    // CMA-ES (200 evals, lambda = 6 => ~33 generations)
    let cma_setup = OptSetup {
        vars,
        objectives: vec![min_obj("branin")],
        constraints: vec![],
        settings: OptSettings { method: OptMethod::CmaEs, max_evals: 200, seed: 42, ..Default::default() },
    };
    let cma_res = optimize_fn(&cma_setup, |x| Ok((vec![branin_hoo(x)], vec![]))).unwrap();
    let cma_best = &cma_res.candidates[cma_res.best_index.expect("CMA-ES best candidate")];
    let cma_err = (cma_best.objectives[0] - f_star).abs();
    assert!(cma_err < 1e-4, "Branin CMA-ES best f = {}, exact f* = {f_star}, err = {cma_err}", cma_best.objectives[0]);
}

#[test]
fn rosenbrock_lbfgsb_bobyqa_and_nelder_mead() {
    // 1. L-BFGS-B with analytical gradient (d = 10, max_evals = 150, f* = 0 at x = 1)
    let d10 = 10;
    let x0_10 = vec![0.0; d10];
    let lo10 = vec![-2.0; d10];
    let hi10 = vec![2.0; d10];
    let cfg = LbfgsbConfig { max_iter: 150, m: 10, gtol: 1e-8, ftol: 1e-14, max_evals: 150 };
    let lbfgs_res = minimize_box(&x0_10, &lo10, &hi10, &cfg, &mut rosenbrock_val_and_grad);
    assert!(
        lbfgs_res.f < 1e-8,
        "Rosenbrock d=10 L-BFGS-B f = {}, expected < 1e-8 (evals = {})",
        lbfgs_res.f,
        lbfgs_res.evals
    );
    for (j, &xj) in lbfgs_res.x.iter().enumerate() {
        assert!((xj - 1.0).abs() < 1e-3, "Rosenbrock d=10 L-BFGS-B x[{j}] = {xj}, expected 1.0");
    }

    // Also verify finite-difference L-BFGS-B through optimize_fn on d = 2
    let fd_setup = OptSetup {
        vars: vec![cont_var("x0", -2.0, 2.0, Some(0.0)), cont_var("x1", -2.0, 2.0, Some(0.0))],
        objectives: vec![min_obj("rosen")],
        constraints: vec![],
        settings: OptSettings { method: OptMethod::LbfgsB, max_evals: 200, seed: 42, ..Default::default() },
    };
    let fd_res = optimize_fn(&fd_setup, |x| Ok((vec![rosenbrock(x)], vec![]))).unwrap();
    let fd_best = &fd_res.candidates[fd_res.best_index.expect("FD L-BFGS-B best")];
    assert!(
        fd_best.objectives[0] < 1e-6,
        "Rosenbrock d=2 optimize_fn L-BFGS-B f = {}, expected < 1e-6",
        fd_best.objectives[0]
    );

    // 2. BOBYQA (d = 4, max_evals = 300, < 1e-3) via optimize_fn
    let bobyqa_vars: Vec<DesignVar> = (0..4).map(|j| cont_var(&format!("x{j}"), -2.0, 2.0, Some(0.0))).collect();
    let bobyqa_setup = OptSetup {
        vars: bobyqa_vars,
        objectives: vec![min_obj("rosen")],
        constraints: vec![],
        settings: OptSettings { method: OptMethod::Bobyqa, max_evals: 300, seed: 42, ..Default::default() },
    };
    let bob_res = optimize_fn(&bobyqa_setup, |x| Ok((vec![rosenbrock(x)], vec![]))).unwrap();
    let bob_best = &bob_res.candidates[bob_res.best_index.expect("BOBYQA best")];
    assert!(bob_best.objectives[0] < 1e-3, "Rosenbrock d=4 BOBYQA f = {}, expected < 1e-3", bob_best.objectives[0]);

    // 3. Nelder-Mead (d = 2, max_evals = 300, < 1e-4) via optimize_fn
    let nm_vars = vec![cont_var("x0", -2.0, 2.0, Some(-0.5)), cont_var("x1", -2.0, 2.0, Some(0.5))];
    let nm_setup = OptSetup {
        vars: nm_vars,
        objectives: vec![min_obj("rosen")],
        constraints: vec![],
        settings: OptSettings { method: OptMethod::NelderMead, max_evals: 300, seed: 42, ..Default::default() },
    };
    let nm_res = optimize_fn(&nm_setup, |x| Ok((vec![rosenbrock(x)], vec![]))).unwrap();
    let nm_best = &nm_res.candidates[nm_res.best_index.expect("Nelder-Mead best")];
    assert!(nm_best.objectives[0] < 1e-4, "Rosenbrock d=2 Nelder-Mead f = {}, expected < 1e-4", nm_best.objectives[0]);
}

#[test]
fn constrained_quadratic_bo_and_cmaes() {
    // min x1^2 + x2^2 s.t. g = 2 - x1 - x2 <= 0 on [0, 3]^2
    // KKT optimum: x* = (1, 1), f* = 2.0, g(x*) = 0.0
    let eval = |x: &[f64]| -> Result<(Vec<f64>, Vec<f64>), String> {
        let f = x[0] * x[0] + x[1] * x[1];
        let g = 2.0 - x[0] - x[1];
        Ok((vec![f], vec![g]))
    };
    let vars = vec![cont_var("x1", 0.0, 3.0, None), cont_var("x2", 0.0, 3.0, None)];
    let con_spec =
        omp::opt::schema::Constraint { name: "sum_ge_2".into(), expr: "2 - x1 - x2".into(), ..Default::default() };

    let bo_setup = OptSetup {
        vars: vars.clone(),
        objectives: vec![min_obj("r2")],
        constraints: vec![con_spec.clone()],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 12,
            max_evals: 50,
            seed: 42,
            ..Default::default()
        },
    };
    let bo_res = optimize_fn(&bo_setup, eval).unwrap();
    let bo_best = &bo_res.candidates[bo_res.best_index.expect("Constrained BO best")];
    assert!(bo_best.feasible, "Constrained BO best must be feasible (g = {:?})", bo_best.constraints);
    assert!((bo_best.objectives[0] - 2.0).abs() < 0.02, "Constrained BO f = {}, expected 2.0", bo_best.objectives[0]);
    assert!(
        (bo_best.params[0] - 1.0).abs() < 0.15 && (bo_best.params[1] - 1.0).abs() < 0.15,
        "Constrained BO x = {:?}, expected (1, 1)",
        bo_best.params
    );

    let cma_setup = OptSetup {
        vars,
        objectives: vec![min_obj("r2")],
        constraints: vec![con_spec],
        settings: OptSettings { method: OptMethod::CmaEs, max_evals: 400, seed: 42, ..Default::default() },
    };
    let cma_res = optimize_fn(&cma_setup, eval).unwrap();
    let cma_best = &cma_res.candidates[cma_res.best_index.expect("Constrained CMA-ES best")];
    assert!(cma_best.feasible, "Constrained CMA-ES best must be feasible (g = {:?})", cma_best.constraints);
    assert!(
        (cma_best.objectives[0] - 2.0).abs() < 1e-3,
        "Constrained CMA-ES f = {}, expected 2.0",
        cma_best.objectives[0]
    );
    assert!(
        (cma_best.params[0] - 1.0).abs() < 0.03 && (cma_best.params[1] - 1.0).abs() < 0.03,
        "Constrained CMA-ES x = {:?}, expected (1, 1)",
        cma_best.params
    );
}

#[test]
fn zdt1_nsga2_hypervolume() {
    // ZDT1 (d = 5): f1 = x0, g = 1 + 9/(d-1) * sum_{i=1..d-1} x_i, f2 = g * (1 - sqrt(f1/g))
    // True Pareto front: g = 1, f2 = 1 - sqrt(f1).
    // Exact hypervolume w.r.t. ref [1.1, 1.1]: 1.1*0.1 + int_0^1 (1.1 - (1 - sqrt(x))) dx = 1.21 - 1/3 = 0.8766667.
    let d = 5;
    let vars: Vec<DesignVar> = (0..d).map(|j| cont_var(&format!("x{j}"), 0.0, 1.0, None)).collect();
    let setup = OptSetup {
        vars,
        objectives: vec![min_obj("f1"), min_obj("f2")],
        constraints: vec![],
        settings: OptSettings { method: OptMethod::Nsga2, max_evals: 1600, seed: 42, ..Default::default() },
    };
    let res = optimize_fn(&setup, |x| {
        let f1 = x[0];
        let tail: f64 = x[1..].iter().sum();
        let g = 1.0 + 9.0 * tail / (d - 1) as f64;
        let f2 = g * (1.0 - (f1 / g).sqrt());
        Ok((vec![f1, f2], vec![]))
    })
    .unwrap();

    let pareto_pts: Vec<Vec<f64>> =
        res.pareto_indices.iter().map(|&idx| res.candidates[idx].objectives.clone()).collect();
    assert!(pareto_pts.len() >= 10, "expected >= 10 Pareto solutions on ZDT1, got {}", pareto_pts.len());
    let hv = hypervolume(&pareto_pts, &[1.1, 1.1]);
    let exact_hv = 1.21 - 1.0 / 3.0;
    // Discrete 20-point Pareto approximation with 50 generations reaches > 0.85 (~97% of exact HV)
    assert!(
        hv > 0.85 && hv <= exact_hv + 1e-6,
        "ZDT1 NSGA-II hypervolume = {hv:.6}, expected > 0.85 (exact = {exact_hv:.6})"
    );
}
