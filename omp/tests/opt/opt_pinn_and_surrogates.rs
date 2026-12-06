//! Validation tests for Tier-A forward-mode AD (`Dual64`, `DualC64`), Physics-Informed Neural
//! Networks (`MlpPinn`), Radial Basis Function surrogates (`RbfSurrogate` with Rippa LOO),
//! multi-fidelity Co-Kriging (`CoKriging`, `screen_surrogate`, `optimize_fn_multifidelity`), and
//! exact-gradient optimization (`optimize_fn_grad`).
//!
//! References:
//! - 1D steady heat conduction: u''(x) + 2 = 0, u(0) = u(1) = 0 => exact u(x) = x (1 - x).
//! - Forrester et al. (2007), Proc. R. Soc. A 463: f_H(x) = (6x - 2)^2 sin(12x - 4),
//!   f_L(x) = 0.5 f_H(x) + 10(x - 0.5) - 5 on [0, 1], f_H* = -6.020740 at x* = 0.757249.
//! - Rippa (1999), Adv. Comput. Math. 11: exact LOO error formula for RBF interpolation.
//! - Rosenbrock (1960) 10D: f* = 0 at x* = (1, ..., 1).

use omp::opt::ad::{Dual64, DualC64};
use omp::opt::engine::{optimize_fn_grad, optimize_fn_multifidelity};
use omp::opt::gp::{GaussianProcess, MeanKind};
use omp::opt::pinn::{Activation, MlpPinn, PdeResidual, PinnConfig};
use omp::opt::samplers::DomainCodec;
use omp::opt::schema::{
    DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind,
};
use omp::opt::surrogate::{screen_surrogate, CoKriging, RbfKernel, RbfSurrogate, SurrogateModel};
use std::f64::consts::PI;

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

fn assert_rel_close(got: f64, expected: f64, tol: f64, label: &str) {
    let denom = expected.abs().max(1e-12);
    let err = (got - expected).abs() / denom;
    assert!(
        err < tol,
        "{label}: got = {got:.12e}, expected = {expected:.12e}, rel_err = {err:.3e} >= {tol:.1e}"
    );
}

#[test]
fn dual64_and_dualc64_derivatives_match_central_fd() {
    // Real forward-mode AD over transcendental and composite ops
    let f_real = |x: [Dual64<3>; 3]| -> Dual64<3> {
        let [a, b, c] = x;
        (a * b.sin() + c.exp().ln()).hypot(a.powf(1.5) / (b + 2.0)) + b.atan2(c)
    };
    let p = [1.3, 0.7, 2.1];
    let ad = f_real(Dual64::vars(p));
    let h = 1e-6;
    for j in 0..3 {
        let mut pp = p;
        let mut pm = p;
        pp[j] += h;
        pm[j] -= h;
        let fp = f_real([Dual64::constant(pp[0]), Dual64::constant(pp[1]), Dual64::constant(pp[2])]).val;
        let fm = f_real([Dual64::constant(pm[0]), Dual64::constant(pm[1]), Dual64::constant(pm[2])]).val;
        let fd = (fp - fm) / (2.0 * h);
        assert_rel_close(ad.grad[j], fd, 1e-9, &format!("Dual64 grad[{j}]"));
    }

    // Complex forward-mode AD on a series-parallel RLC divider transfer function H(R, L)
    let w = 2.0 * PI * 1500.0;
    let c_cap = 1.5e-6;
    let r_load = 100.0;
    let eval_rlc = |r: Dual64<2>, l: Dual64<2>| -> (Dual64<2>, Dual64<2>) {
        let j = DualC64::i();
        let z_ser = DualC64::from_real(r) + j * (l * w);
        let y_load = DualC64::constant(1.0 / r_load, w * c_cap);
        let h_tf = (DualC64::constant(1.0, 0.0) + z_ser * y_load).inv();
        (h_tf.norm(), h_tf.arg())
    };
    let rl = [25.0, 4.0e-3];
    let [dr, dl] = Dual64::vars(rl);
    let (mag, phase) = eval_rlc(dr, dl);
    let hr = 1e-4;
    let hl = 1e-8;
    let (mp_r, pp_r) = eval_rlc(Dual64::constant(rl[0] + hr), Dual64::constant(rl[1]));
    let (mm_r, pm_r) = eval_rlc(Dual64::constant(rl[0] - hr), Dual64::constant(rl[1]));
    let (mp_l, pp_l) = eval_rlc(Dual64::constant(rl[0]), Dual64::constant(rl[1] + hl));
    let (mm_l, pm_l) = eval_rlc(Dual64::constant(rl[0]), Dual64::constant(rl[1] - hl));

    assert_rel_close(mag.grad[0], (mp_r.val - mm_r.val) / (2.0 * hr), 1e-9, "DualC64 d|H|/dR");
    assert_rel_close(mag.grad[1], (mp_l.val - mm_l.val) / (2.0 * hl), 1e-9, "DualC64 d|H|/dL");
    assert_rel_close(phase.grad[0], (pp_r.val - pm_r.val) / (2.0 * hr), 1e-9, "DualC64 darg(H)/dR");
    assert_rel_close(phase.grad[1], (pp_l.val - pm_l.val) / (2.0 * hl), 1e-9, "DualC64 darg(H)/dL");
}

#[test]
fn mlp_pinn_solves_1d_steady_heat_conduction() {
    // u'' + 2 = 0 on [0, 1], u(0) = 0, u(1) = 0 => exact u(x) = x (1 - x)
    let n_col = 25;
    let collocation: Vec<Vec<f64>> = (1..=n_col)
        .map(|i| vec![i as f64 / (n_col + 1) as f64])
        .collect();
    let bc_x = vec![vec![0.0], vec![1.0]];
    let bc_y = vec![0.0, 0.0];
    let pde = PdeResidual::SteadyHeat1D { q_over_k: 2.0 };
    let cfg = PinnConfig {
        hidden: vec![32, 32],
        activation: Activation::Tanh,
        epochs: 800,
        lr: 5e-3,
        lbfgs_iters: 150,
        lambda_data: 1.0,
        lambda_pde: 1.0,
        lambda_bc: 10.0,
        lambda_cons: 1.0,
        seed: 42,
        residual_scale: None,
    };

    let pinn = MlpPinn::fit(1, &[], &[], &collocation, &bc_x, &bc_y, Some(&pde), None, &cfg)
        .expect("MlpPinn fit SteadyHeat1D");
    let pde_rmse = pinn.eval_pde_rmse(&collocation, &pde);
    assert!(pde_rmse < 1e-2, "SteadyHeat1D PDE RMSE = {pde_rmse:.3e}, expected < 1e-2");

    let mut max_err = 0.0f64;
    for k in 0..=40 {
        let x = k as f64 / 40.0;
        let u_pred = pinn.predict(&[x]);
        let u_exact = x * (1.0 - x);
        max_err = max_err.max((u_pred - u_exact).abs());
    }
    assert!(max_err < 1e-2, "SteadyHeat1D max pointwise error = {max_err:.3e}, expected < 1e-2");
}

#[test]
fn rbf_surrogate_rippa_loo_and_gradient() {
    let f = |x: &[f64]| (x[0] * PI).sin() + 0.5 * (x[1] - 0.3).powi(2) + 0.2 * x[0] * x[1];
    let mut x_train = Vec::new();
    let mut y_train = Vec::new();
    for i in 0..6 {
        for j in 0..6 {
            let pt = vec![i as f64 / 5.0, j as f64 / 5.0];
            y_train.push(f(&pt));
            x_train.push(pt);
        }
    }

    let rbf = RbfSurrogate::fit(&x_train, &y_train, RbfKernel::ThinPlateSpline)
        .expect("RbfSurrogate TPS fit");
    assert!(rbf.q2_loo > 0.95, "RBF Rippa LOO Q2 = {:.4}, expected > 0.95", rbf.q2_loo);

    let pt = [0.43, 0.67];
    let g_ad = rbf.predict_grad(&pt);
    let h = 1e-6;
    for j in 0..2 {
        let mut pp = pt;
        let mut pm = pt;
        pp[j] += h;
        pm[j] -= h;
        let fd = (rbf.predict(&pp) - rbf.predict(&pm)) / (2.0 * h);
        assert_rel_close(g_ad[j], fd, 1e-8, &format!("RbfSurrogate predict_grad[{j}]"));
    }
}

fn forrester_high(x: f64) -> f64 {
    let a = 6.0 * x - 2.0;
    a * a * (12.0 * x - 4.0).sin()
}

fn forrester_low(x: f64) -> f64 {
    0.5 * forrester_high(x) + 10.0 * (x - 0.5) - 5.0
}

#[test]
fn cokriging_forrester_and_surrogate_screening() {
    // Forrester et al. (2007): n_L = 11, n_H = 4
    let x_low: Vec<Vec<f64>> = (0..11).map(|i| vec![i as f64 / 10.0]).collect();
    let y_low: Vec<f64> = x_low.iter().map(|x| forrester_low(x[0])).collect();
    let x_high = vec![vec![0.0], vec![0.4], vec![0.6], vec![1.0]];
    let y_high: Vec<f64> = x_high.iter().map(|x| forrester_high(x[0])).collect();

    let ck = CoKriging::fit(&x_low, &y_low, &x_high, &y_high, 42).expect("CoKriging fit");
    let gp_hf = GaussianProcess::fit(&x_high, &y_high, MeanKind::Universal, 4, 42)
        .expect("Single-fidelity GP fit");

    let n_test = 101;
    let mut sse_ck = 0.0;
    let mut sse_gp = 0.0;
    for i in 0..n_test {
        let x = i as f64 / (n_test - 1) as f64;
        let yt = forrester_high(x);
        sse_ck += (ck.predict(&[x]).0 - yt).powi(2);
        sse_gp += (gp_hf.predict(&[x]).0 - yt).powi(2);
    }
    let rmse_ck = (sse_ck / n_test as f64).sqrt();
    let rmse_gp = (sse_gp / n_test as f64).sqrt();
    assert!(
        rmse_ck < rmse_gp,
        "CoKriging RMSE ({rmse_ck:.4}) should beat single-fidelity GP RMSE ({rmse_gp:.4}) on Forrester"
    );

    // CoKriging spatial gradient vs FD
    let x_probe = [0.72];
    let (g_ck, _) = ck.predict_grad(&x_probe);
    let h = 1e-6;
    let fd_ck = (ck.predict(&[x_probe[0] + h]).0 - ck.predict(&[x_probe[0] - h]).0) / (2.0 * h);
    assert_rel_close(g_ck[0], fd_ck, 1e-7, "CoKriging predict_grad");

    // Infill suggestion
    let best_y = y_high.iter().copied().fold(f64::INFINITY, f64::min);
    let (x_next, _is_hf) = ck.suggest_mf_next(best_y, 1.0, 10.0, 42);
    assert_eq!(x_next.len(), 1);
    assert!((0.0..=1.0).contains(&x_next[0]) && x_next[0].is_finite());

    // Surrogate screening returns unverified candidates with finite predictive std
    let vars = vec![cont_var("x", 0.0, 1.0, Some(0.5))];
    let objs = vec![min_obj("forrester")];
    let codec = DomainCodec::new(vars.clone()).unwrap();
    let screened = screen_surrogate(
        &codec,
        &[SurrogateModel::CoKriging(ck)],
        &[],
        &objs,
        &[],
        128,
        4,
        42,
    );
    assert!(!screened.is_empty(), "screen_surrogate should return candidates");
    for c in &screened {
        assert!(!c.verified, "screened candidates must have verified == false");
        assert_eq!(c.pred_std.len(), 1);
        assert!(c.pred_std[0].is_finite() && c.pred_std[0] >= 0.0);
    }

    // End-to-end multi-fidelity optimization on Forrester (exact minimum f* = -6.020740 at x* = 0.757249)
    let mf_setup = OptSetup {
        vars,
        objectives: objs,
        constraints: vec![],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 10,
            max_evals: 12,
            seed: 42,
            ..Default::default()
        },
    };
    let mf_res = optimize_fn_multifidelity(
        &mf_setup,
        1.0,
        10.0,
        |x| Ok((vec![forrester_low(x[0])], vec![])),
        |x| Ok((vec![forrester_high(x[0])], vec![])),
    )
    .expect("optimize_fn_multifidelity");
    let best = &mf_res.candidates[mf_res.best_index.expect("MF best candidate")];
    assert!(
        (best.objectives[0] - (-6.020_740_056)).abs() < 0.25,
        "Forrester MF best f = {:.4} vs exact -6.0207",
        best.objectives[0]
    );
}

#[test]
fn optimize_fn_grad_solves_10d_rosenbrock() {
    let d = 10;
    let vars: Vec<DesignVar> = (0..d)
        .map(|j| cont_var(&format!("x{j}"), -2.0, 2.0, Some(0.0)))
        .collect();
    let setup = OptSetup {
        vars,
        objectives: vec![min_obj("rosenbrock")],
        constraints: vec![],
        settings: OptSettings {
            method: OptMethod::LbfgsB,
            max_evals: 150,
            seed: 42,
            ..Default::default()
        },
    };
    let res = optimize_fn_grad(&setup, |x| {
        let mut f = 0.0;
        let mut g = vec![0.0; x.len()];
        for i in 0..(x.len() - 1) {
            let t1 = x[i + 1] - x[i] * x[i];
            let t2 = 1.0 - x[i];
            f += 100.0 * t1 * t1 + t2 * t2;
            g[i] += -400.0 * x[i] * t1 - 2.0 * t2;
            g[i + 1] += 200.0 * t1;
        }
        Ok((vec![f], vec![], vec![g], vec![]))
    })
    .expect("optimize_fn_grad 10D Rosenbrock");
    let best = &res.candidates[res.best_index.expect("best candidate")];
    assert!(
        best.objectives[0] < 1e-8,
        "10D Rosenbrock optimize_fn_grad f = {:.3e}, expected < 1e-8",
        best.objectives[0]
    );
    for (j, &xj) in best.params.iter().enumerate() {
        assert!((xj - 1.0).abs() < 1e-3, "x[{j}] = {xj:.6}, expected 1.0");
    }
}
