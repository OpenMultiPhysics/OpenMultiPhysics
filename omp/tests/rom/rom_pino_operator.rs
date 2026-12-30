//! Validation tests for the Physics-Informed Neural Operator (PINO) engine (`omp::rom::pino`).
//!
//! Covers exact reverse-mode input gradients (`predict_with_input_grad`) on 1D non-periodic and 2D
//! periodic operators (including Bluestein non-power-of-two FFTs), variable-conductivity 1D steady
//! heat conduction with zero-shot 2x super-resolution and test-time optimization (TTO), periodic
//! discretization invariance against the exact Fourier symbol of $(I - \gamma \partial_{xx})^{-1}$,
//! the 1D viscous Burgers' equation against the exact Cole-Hopf solution, exact laminar 2D
//! Kolmogorov steady vorticity residual, compact 2D Darcy operator learning, `.omprom` round-trip,
//! `ctl_rom` (`RomBlock`) integration, C99 header export, and parametric `from_snapshots`.
//!
//! References:
//! - Z. Li, H. Zheng, N. Kovachki, D. Jin, H. Chen, B. Liu, K. Azizzadenesheli, A. Anandkumar,
//!   "Physics-Informed Neural Operator for Learning Partial Differential Equations",
//!   arXiv:2111.03794 (2021) / *ACM-IMS J. Data Sci.* 1(3) (2024) 1-27.
//! - E. Hopf, "The partial differential equation $u_t + u u_x = \mu u_{xx}$",
//!   *Comm. Pure Appl. Math.* 3 (1950) 201-230; J. D. Cole, "On a quasi-linear parabolic equation
//!   occurring in aerodynamics", *Quart. Appl. Math.* 9 (1951) 225-236.

use crate::common::measure;
use omp::rom::block::RomBlock;
use omp::rom::io::{RomFile, read_gz_json};
use omp::rom::{
    DiffMethod, FieldLocation, FieldMeta, PadMode, PinoActivation, PinoBcPoint, PinoConfig, PinoGrid, PinoModel,
    PinoPde, PinoSample, PinoTtoConfig, SnapshotSet, parse_pino_pde,
};
use std::f64::consts::PI;

struct TempFileGuard(std::path::PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn rel_l2(pred: &[f64], truth: &[f64]) -> f64 {
    assert_eq!(pred.len(), truth.len());
    let mut num = 0.0;
    let mut den = 0.0;
    for (&p, &t) in pred.iter().zip(truth) {
        let d = p - t;
        num += d * d;
        den += t * t;
    }
    (num / den.max(1e-30)).sqrt()
}

/// 8-point Gauss-Legendre nodes and weights on [-1, 1] (exact for degree <= 15).
const GL8_X: [f64; 8] = [
    -0.960_289_856_497_536_3,
    -0.796_666_477_413_626_7,
    -0.525_532_409_916_329_0,
    -0.183_434_642_495_649_8,
    0.183_434_642_495_649_8,
    0.525_532_409_916_329_0,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GL8_W: [f64; 8] = [
    0.101_228_536_290_376_3,
    0.222_381_034_453_374_5,
    0.313_706_645_877_887_3,
    0.362_683_783_378_362_0,
    0.362_683_783_378_362_0,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];

/// Exact solution of $-\frac{d}{dx}((1 + \alpha \sin(\pi x)) u'(x)) = 2$ on $[0, 1]$,
/// $u(0) = u(1) = 0$: by symmetry around $x = 1/2$, $u'(1/2) = 0$, so
/// $u'(x) = (1 - 2x) / (1 + \alpha \sin(\pi x))$ and $u(x) = \int_0^x u'(s)\,ds$.
fn exact_var_k_heat_1d(xs: &[f64], alpha: f64) -> Vec<f64> {
    let mut u = vec![0.0; xs.len()];
    let mut acc = 0.0;
    for i in 1..xs.len() {
        let a = xs[i - 1];
        let b = xs[i];
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        let mut seg = 0.0;
        for q in 0..8 {
            let s = mid + half * GL8_X[q];
            let k = 1.0 + alpha * (PI * s).sin();
            seg += GL8_W[q] * (1.0 - 2.0 * s) / k;
        }
        acc += half * seg;
        u[i] = acc;
    }
    u
}

/// Exact Cole-Hopf solution of 1D viscous Burgers' equation $u_t + u u_x = \nu u_{xx}$ on
/// periodic $x \in [0, 2\pi]$ generated from the exact heat solution
/// $\phi(x, t) = 1 + c_1 e^{-\nu t} \cos(x) + c_2 e^{-4\nu t} \cos(2x - 0.5) > 0$,
/// $u(x, t) = -2\nu \phi_x / \phi$.
fn exact_burgers_cole_hopf(x: f64, t: f64, nu: f64, c1: f64, c2: f64) -> f64 {
    let e1 = (-nu * t).exp();
    let e2 = (-4.0 * nu * t).exp();
    let phi = 1.0 + c1 * e1 * x.cos() + c2 * e2 * (2.0 * x - 0.5).cos();
    let phi_x = -c1 * e1 * x.sin() - 2.0 * c2 * e2 * (2.0 * x - 0.5).sin();
    -2.0 * nu * phi_x / phi
}

/// Conservative arithmetic-face-flux SOR reference solver for 2D Darcy flow
/// $-\nabla \cdot (a(x, y) \nabla u) = f$ on $[0, 1]^2$ with $u|_{\partial\Omega} = 0$.
fn solve_darcy_2d_conservative(a: &[f64], nx: usize, ny: usize, forcing: f64) -> Vec<f64> {
    let hx = 1.0 / (nx - 1) as f64;
    let hy = 1.0 / (ny - 1) as f64;
    let idx2 = 1.0 / (hx * hx);
    let idy2 = 1.0 / (hy * hy);
    let mut u = vec![0.0; nx * ny];
    let omega = 1.55;
    for _ in 0..2000 {
        let mut max_delta = 0.0_f64;
        for ix in 1..(nx - 1) {
            for iy in 1..(ny - 1) {
                let c = ix * ny + iy;
                let xp = (ix + 1) * ny + iy;
                let xm = (ix - 1) * ny + iy;
                let yp = ix * ny + (iy + 1);
                let ym = ix * ny + (iy - 1);
                let axp = 0.5 * (a[c] + a[xp]);
                let axm = 0.5 * (a[xm] + a[c]);
                let ayp = 0.5 * (a[c] + a[yp]);
                let aym = 0.5 * (a[ym] + a[c]);
                let diag = (axp + axm) * idx2 + (ayp + aym) * idy2;
                let nb = (axp * u[xp] + axm * u[xm]) * idx2 + (ayp * u[yp] + aym * u[ym]) * idy2;
                let u_new = (1.0 - omega) * u[c] + omega * (forcing + nb) / diag;
                max_delta = max_delta.max((u_new - u[c]).abs());
                u[c] = u_new;
            }
        }
        if max_delta < 1e-13 {
            break;
        }
    }
    u
}

/// Exact Navier double-Fourier series solution of $-c_0 \Delta u = f$ on $[0, 1]^2$,
/// $u|_{\partial\Omega} = 0$: $u(x, y) = \frac{16 f}{c_0 \pi^4} \sum_{m, n \text{ odd}} \frac{\sin(m\pi x)\sin(n\pi y)}{m n (m^2 + n^2)}$.
fn exact_poisson_square_navier(x: f64, y: f64, c0: f64, forcing: f64) -> f64 {
    let mut s = 0.0;
    for km in 0..16 {
        let m = (2 * km + 1) as f64;
        let sm = (m * PI * x).sin();
        for kn in 0..16 {
            let n = (2 * kn + 1) as f64;
            s += sm * (n * PI * y).sin() / (m * n * (m * m + n * n));
        }
    }
    16.0 * forcing * s / (c0 * PI.powi(4))
}

#[test]
fn pino_1d_and_2d_exact_input_gradients_match_central_fd() {
    // Optimal central-FD step in IEEE-754 f64 balancing O(h^2) truncation against
    // O(eps_mach * |L| / (2h)) subtractive cancellation is h ~ eps_mach^(1/3) ~ 6e-6.
    let h = 1e-5;

    // 1. 1D non-periodic operator with Reflect padding + GELU activation + multi-channel I/O
    let grid_1d = PinoGrid::Grid1d { n: 12, domain: (0.0, 1.0), periodic: false };
    let n1 = grid_1d.len();
    let xs1 = grid_1d.coords_x();
    let samples_1d: Vec<PinoSample> = [0.7_f64, 1.3]
        .iter()
        .map(|&s| {
            let mut inp = vec![0.0; n1 * 2];
            let mut tgt = vec![0.0; n1 * 2];
            for (i, &x) in xs1.iter().enumerate() {
                inp[2 * i] = s * (PI * x).sin() + 0.2 * x;
                inp[2 * i + 1] = (2.0 * PI * x).cos() - 0.3 * s;
                tgt[2 * i] = s * x * (1.0 - x);
                tgt[2 * i + 1] = 0.5 * (PI * x).cos() + 0.1 * s;
            }
            PinoSample { input: inp, target: Some(tgt), target_grid: None, ic_values: None, bc_constraints: vec![] }
        })
        .collect();
    let cfg_1d = PinoConfig {
        grid: grid_1d,
        in_channels: 2,
        out_channels: 2,
        width: 6,
        proj_width: 8,
        n_layers: 2,
        modes_x: 4,
        modes_y: 0,
        pad: 3,
        pad_mode: PadMode::Reflect,
        activation: PinoActivation::Gelu,
        append_grid: true,
        pde: PinoPde::None,
        epochs: 2,
        lbfgs_iters: 0,
        seed: 11,
        ..Default::default()
    };
    let model_1d = PinoModel::train(&samples_1d, cfg_1d, FieldMeta::default()).expect("train 1D PINO");
    let a1: Vec<f64> = (0..(n1 * 2)).map(|k| 0.4 + 0.35 * (0.7 * k as f64).sin()).collect();
    let g_out1: Vec<f64> = (0..(n1 * 2)).map(|k| 0.5 * (0.5 * k as f64 + 0.3).cos() + 0.1).collect();

    let (y1, g_in1) = model_1d.predict_with_input_grad(&a1, &g_out1);
    let y1_fwd = model_1d.predict(&a1);
    let fwd_diff_1d = y1.iter().zip(&y1_fwd).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(fwd_diff_1d < 1e-14, "1D predict_with_input_grad forward mismatch {fwd_diff_1d:.3e}");

    let g1_norm = g_in1.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(g1_norm > 1e-4, "1D input gradient is unexpectedly near zero: {g1_norm:.3e}");
    let mut max_rel_1d = 0.0_f64;
    let mut max_abs_1d = 0.0_f64;
    for k in 0..a1.len() {
        let mut ap = a1.clone();
        let mut am = a1.clone();
        ap[k] += h;
        am[k] -= h;
        let lp: f64 = model_1d.predict(&ap).iter().zip(&g_out1).map(|(y, g)| y * g).sum();
        let lm: f64 = model_1d.predict(&am).iter().zip(&g_out1).map(|(y, g)| y * g).sum();
        let fd = (lp - lm) / (2.0 * h);
        let err = (g_in1[k] - fd).abs();
        let denom = g_in1[k].abs().max(fd.abs()).max(1e-8 * g1_norm);
        max_abs_1d = max_abs_1d.max(err);
        max_rel_1d = max_rel_1d.max(err / denom);
    }
    measure("pino_1d_input_grad_max_rel_err", max_rel_1d, 0.0);
    // Exact reverse-mode adjoint vs O(h^2) central FD with optimal h = 1e-5.
    assert!(
        max_abs_1d / g1_norm < 1e-9,
        "1D PINO input gradient max normalized abs error {:.3e} >= 1e-9",
        max_abs_1d / g1_norm
    );
    assert!(max_rel_1d < 1e-6, "1D PINO input gradient max rel error {max_rel_1d:.3e} >= 1e-6");

    // 2. 2D periodic operator with SiLU activation and non-power-of-two ny = 6 (Bluestein FFT adjoint)
    let grid_2d = PinoGrid::Grid2d {
        nx: 8,
        ny: 6,
        domain_x: (0.0, 1.0),
        domain_y: (0.0, 2.0),
        periodic_x: true,
        periodic_y: true,
    };
    let n2 = grid_2d.len();
    let xs2 = grid_2d.coords_x();
    let ys2 = grid_2d.coords_y();
    let samples_2d: Vec<PinoSample> = [0.6_f64, 1.4]
        .iter()
        .map(|&s| {
            let mut inp = vec![0.0; n2 * 2];
            let mut tgt = vec![0.0; n2 * 2];
            for (ix, &x) in xs2.iter().enumerate() {
                for (iy, &y) in ys2.iter().enumerate() {
                    let p = ix * 6 + iy;
                    inp[2 * p] = s * (2.0 * PI * x).sin() + 0.3 * (PI * y).cos();
                    inp[2 * p + 1] = 0.5 * (2.0 * PI * x + PI * y).cos() + 0.2 * s;
                    tgt[2 * p] = 0.4 * s * (2.0 * PI * x).cos() * (PI * y).sin();
                    tgt[2 * p + 1] = 0.2 * s + (PI * y).sin();
                }
            }
            PinoSample { input: inp, target: Some(tgt), target_grid: None, ic_values: None, bc_constraints: vec![] }
        })
        .collect();
    let cfg_2d = PinoConfig {
        grid: grid_2d,
        in_channels: 2,
        out_channels: 2,
        width: 4,
        proj_width: 6,
        n_layers: 2,
        modes_x: 3,
        modes_y: 3,
        pad: 0,
        pad_mode: PadMode::None,
        activation: PinoActivation::Silu,
        append_grid: true,
        pde: PinoPde::None,
        epochs: 2,
        lbfgs_iters: 0,
        seed: 23,
        ..Default::default()
    };
    let model_2d = PinoModel::train(&samples_2d, cfg_2d, FieldMeta::default()).expect("train 2D PINO");
    let a2: Vec<f64> = (0..(n2 * 2)).map(|k| -0.2 + 0.4 * (0.37 * k as f64).cos()).collect();
    let g_out2: Vec<f64> = (0..(n2 * 2)).map(|k| 0.3 * (0.43 * k as f64 + 0.7).sin() - 0.1).collect();

    let (y2, g_in2) = model_2d.predict_with_input_grad(&a2, &g_out2);
    let y2_fwd = model_2d.predict(&a2);
    let fwd_diff_2d = y2.iter().zip(&y2_fwd).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(fwd_diff_2d < 1e-14, "2D predict_with_input_grad forward mismatch {fwd_diff_2d:.3e}");

    let g2_norm = g_in2.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(g2_norm > 1e-4, "2D input gradient is unexpectedly near zero: {g2_norm:.3e}");
    let mut max_rel_2d = 0.0_f64;
    for k in 0..a2.len() {
        let mut ap = a2.clone();
        let mut am = a2.clone();
        ap[k] += h;
        am[k] -= h;
        let lp: f64 = model_2d.predict(&ap).iter().zip(&g_out2).map(|(y, g)| y * g).sum();
        let lm: f64 = model_2d.predict(&am).iter().zip(&g_out2).map(|(y, g)| y * g).sum();
        let fd = (lp - lm) / (2.0 * h);
        let denom = g_in2[k].abs().max(fd.abs()).max(1e-8 * g2_norm);
        max_rel_2d = max_rel_2d.max((g_in2[k] - fd).abs() / denom);
    }
    measure("pino_2d_input_grad_max_rel_err", max_rel_2d, 0.0);
    assert!(max_rel_2d < 1e-6, "2D PINO input gradient max rel error {max_rel_2d:.3e} >= 1e-6");
}

#[test]
fn pino_1d_steady_heat_super_resolution_and_tto() {
    // Variable-conductivity 1D steady heat conduction:
    //   -d/dx((1 + alpha * sin(pi * x)) du/dx) = 2, u(0) = u(1) = 0.
    let grid_32 = PinoGrid::Grid1d { n: 32, domain: (0.0, 1.0), periodic: false };
    let grid_64 = PinoGrid::Grid1d { n: 64, domain: (0.0, 1.0), periodic: false };
    let xs_32 = grid_32.coords_x();
    let xs_64 = grid_64.coords_x();

    // Sanity check exact Gauss-Legendre reference at alpha = 0 (u(x) = x(1 - x)) and boundary symmetry.
    let u0_check = exact_var_k_heat_1d(&xs_32, 0.0);
    for (&x, &u) in xs_32.iter().zip(&u0_check) {
        assert!((u - x * (1.0 - x)).abs() < 1e-13, "quadrature reference mismatch at x={x}");
    }
    let u_sym = exact_var_k_heat_1d(&xs_64, 0.65);
    assert!(u_sym[63].abs() < 1e-13, "exact u(1) should vanish by symmetry, got {:.3e}", u_sym[63]);

    let make_bcs = |n: usize| {
        vec![
            PinoBcPoint { idx: 0, channel: 0, value: 0.0, is_neumann: false, axis: 0, sign: -1.0 },
            PinoBcPoint { idx: n - 1, channel: 0, value: 0.0, is_neumann: false, axis: 0, sign: 1.0 },
        ]
    };

    let train_alphas = [0.1_f64, 0.3, 0.5, 0.7, 0.9];
    let samples: Vec<PinoSample> = train_alphas
        .iter()
        .map(|&a| {
            let k_field: Vec<f64> = xs_32.iter().map(|&x| 1.0 + a * (PI * x).sin()).collect();
            let u_field = exact_var_k_heat_1d(&xs_32, a);
            PinoSample {
                input: k_field,
                target: Some(u_field),
                target_grid: None,
                ic_values: None,
                bc_constraints: make_bcs(32),
            }
        })
        .collect();

    let cfg = PinoConfig {
        grid: grid_32.clone(),
        in_channels: 1,
        out_channels: 1,
        width: 14,
        proj_width: 24,
        n_layers: 3,
        modes_x: 8,
        modes_y: 8,
        pad: 4,
        pad_mode: PadMode::Reflect,
        activation: PinoActivation::Gelu,
        append_grid: true,
        pde: PinoPde::SteadyHeat1d { diffusivity: 1.0, source: 2.0, input_is_diffusivity: true },
        diff_method: DiffMethod::Hybrid,
        epochs: 220,
        lr: 5e-3,
        weight_decay: 1e-5,
        lbfgs_iters: 45,
        lambda_data: 1.0,
        lambda_pde: 0.02,
        lambda_ic: 0.0,
        lambda_bc: 10.0,
        relative_l2_data: true,
        seed: 42,
    };

    let meta = FieldMeta { name: "T".into(), unit: "K".into(), location: FieldLocation::Nodes, ..Default::default() };
    let model = PinoModel::train(&samples, cfg, meta).expect("train 1D variable-k steady heat PINO");

    // Unseen alpha = 0.65: (a) coarse N = 32 evaluation
    let alpha_test = 0.65;
    let k_32: Vec<f64> = xs_32.iter().map(|&x| 1.0 + alpha_test * (PI * x).sin()).collect();
    let u_exact_32 = exact_var_k_heat_1d(&xs_32, alpha_test);
    let pred_32 = model.predict(&k_32);
    let err_32 = rel_l2(&pred_32, &u_exact_32);
    measure("pino_heat1d_n32_rel_l2", err_32, 0.0);
    // 5-sample parametric interpolation with 8 Fourier modes and compact AdamW+L-BFGS-B budget: < 5%.
    assert!(err_32 < 5e-2, "N=32 unseen alpha={alpha_test} rel L2 error {err_32:.4e} >= 5e-2");

    // (b) Zero-shot 2x super-resolution at N = 64
    let k_64: Vec<f64> = xs_64.iter().map(|&x| 1.0 + alpha_test * (PI * x).sin()).collect();
    let u_exact_64 = exact_var_k_heat_1d(&xs_64, alpha_test);
    let pred_64 = model.predict_at_resolution(&k_64, &grid_64).expect("zero-shot N=64 super-resolution");
    let err_64_before = rel_l2(&pred_64, &u_exact_64);
    measure("pino_heat1d_n64_zeroshot_rel_l2", err_64_before, 0.0);
    // Zero-shot 2x resolution transfer adds small non-periodic pad-ratio shift (~1.6%): < 8%.
    assert!(err_64_before < 8e-2, "N=64 zero-shot super-res rel L2 error {err_64_before:.4e} >= 8e-2");

    // (c) Test-Time Optimization (TTO) at N = 64 enforcing the fine-grid PDE + Dirichlet BCs
    let tto_sample = PinoSample {
        input: k_64,
        target: None,
        target_grid: Some(grid_64),
        ic_values: None,
        bc_constraints: make_bcs(64),
    };
    let tto_cfg = PinoTtoConfig {
        steps: 160,
        lr: 2e-3,
        lbfgs_iters: 60,
        lambda_pde: 1.0,
        lambda_ic: 0.0,
        lambda_bc: 100.0,
        anchor_weight: 1e-4,
    };
    let tto_res = model.test_time_optimize(&tto_sample, &tto_cfg).expect("N=64 TTO");
    let err_64_after = rel_l2(&tto_res.field, &u_exact_64);
    measure("pino_heat1d_n64_tto_pde_rmse_before", tto_res.pde_rmse_before, 0.0);
    measure("pino_heat1d_n64_tto_pde_rmse_after", tto_res.pde_rmse_after, 0.0);
    measure("pino_heat1d_n64_tto_rel_l2", err_64_after, 0.0);

    assert!(
        tto_res.pde_rmse_before > 0.0 && tto_res.pde_rmse_after < 0.3 * tto_res.pde_rmse_before,
        "TTO did not reduce PDE RMSE by >70%: before = {:.4e}, after = {:.4e}",
        tto_res.pde_rmse_before,
        tto_res.pde_rmse_after
    );
    assert!(
        err_64_after < err_64_before,
        "TTO should improve accuracy against exact N=64 solution: before = {err_64_before:.4e}, after = {err_64_after:.4e}"
    );
}

#[test]
fn pino_periodic_zero_shot_discretization_invariance() {
    // 1. Exact discretization invariance of an untrained periodic FNO with append_grid = false
    //    (single Fourier layer + pointwise lifting/projection on a bandlimited input has zero
    //    aliasing on N = 32, 64, 128, so subsampled outputs match to machine precision).
    let grid_32 = PinoGrid::Grid1d { n: 32, domain: (0.0, 1.0), periodic: true };
    let grid_64 = PinoGrid::Grid1d { n: 64, domain: (0.0, 1.0), periodic: true };
    let grid_128 = PinoGrid::Grid1d { n: 128, domain: (0.0, 1.0), periodic: true };

    let eval_bandlimited = |xs: &[f64]| -> Vec<f64> {
        xs.iter()
            .map(|&x| 0.5 + 0.8 * (2.0 * PI * x).cos() - 0.6 * (4.0 * PI * x).sin() + 0.3 * (6.0 * PI * x).cos())
            .collect()
    };
    let a32 = eval_bandlimited(&grid_32.coords_x());
    let a64 = eval_bandlimited(&grid_64.coords_x());
    let a128 = eval_bandlimited(&grid_128.coords_x());

    let init_sample = PinoSample {
        input: a32.clone(),
        target: Some(a32.clone()),
        target_grid: None,
        ic_values: None,
        bc_constraints: vec![],
    };
    let untrained_cfg = PinoConfig {
        grid: grid_32.clone(),
        in_channels: 1,
        out_channels: 1,
        width: 8,
        proj_width: 12,
        n_layers: 1,
        modes_x: 6,
        modes_y: 0,
        pad: 0,
        pad_mode: PadMode::None,
        activation: PinoActivation::Gelu,
        append_grid: false,
        pde: PinoPde::None,
        epochs: 0,
        lbfgs_iters: 0,
        seed: 7,
        ..Default::default()
    };
    let untrained = PinoModel::train(&[init_sample], untrained_cfg, FieldMeta::default()).expect("init untrained FNO");
    let y32 = untrained.predict(&a32);
    let y64 = untrained.predict_at_resolution(&a64, &grid_64).expect("untrained N=64");
    let y128 = untrained.predict_at_resolution(&a128, &grid_128).expect("untrained N=128");

    let y32_span = y32.iter().copied().fold(f64::NEG_INFINITY, f64::max) - y32.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(y32_span > 1e-4, "untrained FNO output is unexpectedly flat: span = {y32_span:.3e}");
    let diff_64 = (0..32).map(|i| (y64[2 * i] - y32[i]).abs()).fold(0.0_f64, f64::max);
    let diff_128 = (0..32).map(|i| (y128[4 * i] - y32[i]).abs()).fold(0.0_f64, f64::max);
    measure("pino_untrained_res_inv_diff_64", diff_64, 0.0);
    measure("pino_untrained_res_inv_diff_128", diff_128, 0.0);
    // Resolution-invariant 1/N DFT scaling gives exact equality on subsampled nodes up to round-off.
    assert!(diff_64 < 1e-10, "untrained N=32 vs N=64 subsampled max diff {diff_64:.3e} >= 1e-10");
    assert!(diff_128 < 1e-10, "untrained N=32 vs N=128 subsampled max diff {diff_128:.3e} >= 1e-10");

    // 2. Trained periodic smoothing operator u = (I - gamma d_xx)^(-1) a with gamma = 0.05:
    //    exact Fourier symbol H(k) = (1 + 0.05 * (2*pi*k)^2)^(-1).
    let gamma = 0.05_f64;
    let eval_pair = |xs: &[f64], c0: f64, ak: &[f64; 4], bk: &[f64; 4]| -> (Vec<f64>, Vec<f64>) {
        let mut inp = vec![0.0; xs.len()];
        let mut out = vec![0.0; xs.len()];
        for (i, &x) in xs.iter().enumerate() {
            let mut a_val = c0;
            let mut u_val = c0;
            for m in 0..4 {
                let k = (m + 1) as f64;
                let ang = 2.0 * PI * k * x;
                let sym = 1.0 / (1.0 + gamma * (2.0 * PI * k).powi(2));
                let mode = ak[m] * ang.cos() + bk[m] * ang.sin();
                a_val += mode;
                u_val += sym * mode;
            }
            inp[i] = a_val;
            out[i] = u_val;
        }
        (inp, out)
    };

    let xs_32 = grid_32.coords_x();
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_u = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    let mut samples = Vec::with_capacity(16);
    for _ in 0..16 {
        let c0 = 0.6 * next_u();
        let ak = [next_u(), 0.8 * next_u(), 0.6 * next_u(), 0.4 * next_u()];
        let bk = [next_u(), 0.8 * next_u(), 0.6 * next_u(), 0.4 * next_u()];
        let (inp, tgt) = eval_pair(&xs_32, c0, &ak, &bk);
        samples.push(PinoSample {
            input: inp,
            target: Some(tgt),
            target_grid: None,
            ic_values: None,
            bc_constraints: vec![],
        });
    }

    let train_cfg = PinoConfig {
        grid: grid_32.clone(),
        in_channels: 1,
        out_channels: 1,
        width: 12,
        proj_width: 16,
        n_layers: 2,
        modes_x: 6,
        modes_y: 0,
        pad: 0,
        pad_mode: PadMode::None,
        activation: PinoActivation::Gelu,
        append_grid: false,
        pde: PinoPde::None,
        epochs: 200,
        lr: 5e-3,
        weight_decay: 1e-5,
        lbfgs_iters: 50,
        lambda_data: 1.0,
        lambda_pde: 0.0,
        relative_l2_data: true,
        seed: 42,
        ..Default::default()
    };
    let op = PinoModel::train(&samples, train_cfg, FieldMeta::default()).expect("train periodic smoothing operator");

    let c0_t = 0.35;
    let ak_t = [0.70, -0.45, 0.30, -0.20];
    let bk_t = [-0.55, 0.35, -0.25, 0.15];
    for (label, grid) in [("n32", &grid_32), ("n64", &grid_64), ("n128", &grid_128)] {
        let (a_t, u_exact) = eval_pair(&grid.coords_x(), c0_t, &ak_t, &bk_t);
        let pred = op.predict_at_resolution(&a_t, grid).expect("predict periodic operator");
        let err = rel_l2(&pred, &u_exact);
        measure(&format!("pino_periodic_symbol_{label}_rel_l2"), err, 0.0);
        // 16-sample nonlinear FNO approximation of the exact 9-DOF Fourier multiplier: < 5%.
        assert!(err < 5e-2, "periodic smoothing operator at {label} rel L2 error {err:.4e} >= 5e-2");
    }
}

#[test]
fn pino_1d_burgers_cole_hopf_and_tto() {
    // 1D viscous Burgers' equation u_t + u u_x = nu u_xx on x in [0, 2*pi] (periodic), t in [0, 0.5]
    // (Li et al. 2021 Sec. 4.1 benchmark), validated against exact Cole-Hopf analytical solutions.
    let nu = 0.1_f64;
    let nx = 32usize;
    let nt = 12usize;
    let grid = PinoGrid::Grid2d {
        nx,
        ny: nt,
        domain_x: (0.0, 2.0 * PI),
        domain_y: (0.0, 0.5),
        periodic_x: true,
        periodic_y: false,
    };
    let xs = grid.coords_x();
    let ts = grid.coords_y();

    let build_sample = |c1: f64, c2: f64| -> (PinoSample, Vec<f64>) {
        let u0: Vec<f64> = xs.iter().map(|&x| exact_burgers_cole_hopf(x, 0.0, nu, c1, c2)).collect();
        let mut inp = vec![0.0; nx * nt];
        let mut tgt = vec![0.0; nx * nt];
        for (ix, &x) in xs.iter().enumerate() {
            for (it, &t) in ts.iter().enumerate() {
                inp[ix * nt + it] = u0[ix];
                tgt[ix * nt + it] = exact_burgers_cole_hopf(x, t, nu, c1, c2);
            }
        }
        let sample = PinoSample {
            input: inp,
            target: Some(tgt.clone()),
            target_grid: None,
            ic_values: Some(u0),
            bc_constraints: vec![],
        };
        (sample, tgt)
    };

    let mut samples = Vec::with_capacity(9);
    for &c1 in &[0.15_f64, 0.30, 0.45] {
        for &c2 in &[-0.15_f64, 0.0, 0.15] {
            samples.push(build_sample(c1, c2).0);
        }
    }

    let cfg = PinoConfig {
        grid: grid.clone(),
        in_channels: 1,
        out_channels: 1,
        width: 10,
        proj_width: 16,
        n_layers: 2,
        modes_x: 6,
        modes_y: 4,
        pad: 4,
        pad_mode: PadMode::Reflect,
        activation: PinoActivation::Gelu,
        append_grid: true,
        pde: PinoPde::Burgers1d { nu },
        diff_method: DiffMethod::Hybrid,
        epochs: 160,
        lr: 5e-3,
        weight_decay: 1e-5,
        lbfgs_iters: 35,
        lambda_data: 1.0,
        lambda_pde: 0.01,
        lambda_ic: 2.0,
        lambda_bc: 0.0,
        relative_l2_data: true,
        seed: 42,
    };

    let meta = FieldMeta { name: "u".into(), unit: "m/s".into(), location: FieldLocation::Nodes, ..Default::default() };
    let model = PinoModel::train(&samples, cfg, meta).expect("train 1D Burgers space-time PINO");

    // Unseen initial condition inside the convex hull of the training family.
    let (mut test_sample, u_exact) = build_sample(0.37, 0.08);
    test_sample.target = None;

    // Verify exact Cole-Hopf solution satisfies discrete Hybrid Burgers PDE residual to O(dt^2).
    let exact_pde_rmse = model.eval_pde_rmse(&test_sample.input, &u_exact);
    measure("pino_burgers_exact_cole_hopf_pde_rmse", exact_pde_rmse, 0.0);
    assert!(
        exact_pde_rmse < 5e-3,
        "exact Cole-Hopf field should have tiny Burgers PDE residual, got {exact_pde_rmse:.4e}"
    );

    let pred = model.predict(&test_sample.input);
    let err_before = rel_l2(&pred, &u_exact);
    measure("pino_burgers_unseen_rel_l2_before_tto", err_before, 0.0);
    // Compact 9-sample 2D space-time FNO interpolation of nonlinear Burgers' flow: < 8%.
    assert!(err_before < 8e-2, "Burgers unseen IC rel L2 error {err_before:.4e} >= 8e-2");

    // Single-instance TTO reduces the Burgers' PDE residual while preserving solution accuracy.
    let tto_cfg = PinoTtoConfig {
        steps: 120,
        lr: 2e-3,
        lbfgs_iters: 40,
        lambda_pde: 10.0,
        lambda_ic: 50.0,
        lambda_bc: 0.0,
        anchor_weight: 1e-5,
    };
    let tto_res = model.test_time_optimize(&test_sample, &tto_cfg).expect("Burgers TTO");
    let err_after = rel_l2(&tto_res.field, &u_exact);
    measure("pino_burgers_tto_pde_rmse_before", tto_res.pde_rmse_before, 0.0);
    measure("pino_burgers_tto_pde_rmse_after", tto_res.pde_rmse_after, 0.0);
    measure("pino_burgers_unseen_rel_l2_after_tto", err_after, 0.0);

    assert!(
        tto_res.pde_rmse_before > 0.0 && tto_res.pde_rmse_after < 0.5 * tto_res.pde_rmse_before,
        "Burgers TTO did not reduce PDE RMSE by >50%: before = {:.4e}, after = {:.4e}",
        tto_res.pde_rmse_before,
        tto_res.pde_rmse_after
    );
    assert!(err_after < 8e-2, "Burgers TTO drifted from exact Cole-Hopf solution: rel L2 = {err_after:.4e}");
}

#[test]
fn pino_2d_kolmogorov_analytic_residual_and_darcy_operator() {
    // 1. Exact steady laminar 2D Kolmogorov vorticity solution on periodic [0, 1]^2:
    //    forcing f(y) = -A cos(2*pi*k_f*y), exact omega(x, y) = -(A / (nu * (2*pi*k_f)^2)) cos(2*pi*k_f*y),
    //    for which advection u . grad(omega) = 0 identically and -nu Delta omega = f(y).
    let nu = 0.05_f64;
    let forcing_amp = 4.0_f64;
    let forcing_k = 2usize;
    let parsed_ns = parse_pino_pde("navier_stokes_vorticity_2d:nu=0.05,amp=4.0,k=2").expect("parse Kolmogorov PDE");
    assert_eq!(parsed_ns, PinoPde::NavierStokesVorticity2d { nu, forcing_amp, forcing_k });

    let kgrid = PinoGrid::Grid2d {
        nx: 16,
        ny: 16,
        domain_x: (0.0, 1.0),
        domain_y: (0.0, 1.0),
        periodic_x: true,
        periodic_y: true,
    };
    let k_ys = kgrid.coords_y();
    let ky = 2.0 * PI * forcing_k as f64;
    let amp_w = -forcing_amp / (nu * ky * ky);
    let mut omega_exact = vec![0.0; 16 * 16];
    for ix in 0..16 {
        for (iy, &y) in k_ys.iter().enumerate() {
            omega_exact[ix * 16 + iy] = amp_w * (ky * y).cos();
        }
    }
    let zeros_k = vec![0.0; 16 * 16];
    let k_model = PinoModel::train(
        &[PinoSample {
            input: zeros_k.clone(),
            target: Some(omega_exact.clone()),
            target_grid: None,
            ic_values: None,
            bc_constraints: vec![],
        }],
        PinoConfig {
            grid: kgrid,
            width: 4,
            proj_width: 6,
            n_layers: 1,
            modes_x: 3,
            modes_y: 3,
            pad: 0,
            pad_mode: PadMode::None,
            pde: parsed_ns,
            diff_method: DiffMethod::Spectral,
            epochs: 0,
            lbfgs_iters: 0,
            ..Default::default()
        },
        FieldMeta::default(),
    )
    .expect("init Kolmogorov residual evaluator");

    let kolm_rmse = k_model.eval_pde_rmse(&zeros_k, &omega_exact);
    measure("pino_kolmogorov_exact_pde_rmse", kolm_rmse, 0.0);
    // Spectral vorticity-streamfunction kernel is exact on trigonometric eigenmodes up to round-off.
    assert!(kolm_rmse < 1e-10, "exact steady Kolmogorov PDE RMSE = {kolm_rmse:.3e} >= 1e-10");
    let omega_perturbed: Vec<f64> = omega_exact.iter().map(|&w| 1.1 * w).collect();
    let kolm_pert_rmse = k_model.eval_pde_rmse(&zeros_k, &omega_perturbed);
    assert!(kolm_pert_rmse > 0.1, "perturbed Kolmogorov PDE RMSE should be nonzero, got {kolm_pert_rmse:.3e}");

    // 2. Compact 2D Darcy flow operator -div(a(x,y) grad u) = 1 on [0, 1]^2, u|_dOmega = 0.
    let nx = 12usize;
    let ny = 12usize;
    let dgrid = PinoGrid::Grid2d {
        nx,
        ny,
        domain_x: (0.0, 1.0),
        domain_y: (0.0, 1.0),
        periodic_x: false,
        periodic_y: false,
    };
    let dxs = dgrid.coords_x();
    let dys = dgrid.coords_y();
    let forcing = 1.0_f64;

    // Cross-check the conservative 2D Darcy solver against the exact Navier series for constant a = 1.5.
    let a_const = vec![1.5; nx * ny];
    let u_fd_const = solve_darcy_2d_conservative(&a_const, nx, ny, forcing);
    let mut u_navier = vec![0.0; nx * ny];
    for (ix, &x) in dxs.iter().enumerate() {
        for (iy, &y) in dys.iter().enumerate() {
            u_navier[ix * ny + iy] = exact_poisson_square_navier(x, y, 1.5, forcing);
        }
    }
    let fd_vs_navier = rel_l2(&u_fd_const, &u_navier);
    // Second-order FD on 12x12 (h = 1/11) agrees with Navier series to O(h^2) ~ 1%.
    assert!(fd_vs_navier < 2e-2, "2D Darcy FD reference vs Navier series rel L2 = {fd_vs_navier:.4e}");

    let mut d_bcs = Vec::new();
    for ix in 0..nx {
        for iy in 0..ny {
            if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny {
                d_bcs.push(PinoBcPoint { idx: ix * ny + iy, channel: 0, value: 0.0, is_neumann: false, axis: 0, sign: 1.0 });
            }
        }
    }
    let make_darcy = |c0: f64, c1: f64| -> (Vec<f64>, Vec<f64>) {
        let mut a = vec![0.0; nx * ny];
        for (ix, &x) in dxs.iter().enumerate() {
            for (iy, &y) in dys.iter().enumerate() {
                a[ix * ny + iy] = c0 * (1.0 + c1 * (PI * x).sin() * (PI * y).sin());
            }
        }
        let u = solve_darcy_2d_conservative(&a, nx, ny, forcing);
        (a, u)
    };

    let mut d_samples = Vec::with_capacity(9);
    for &c0 in &[1.0_f64, 1.5, 2.0] {
        for &c1 in &[-0.25_f64, 0.0, 0.25] {
            let (a, u) = make_darcy(c0, c1);
            d_samples.push(PinoSample {
                input: a,
                target: Some(u),
                target_grid: None,
                ic_values: None,
                bc_constraints: d_bcs.clone(),
            });
        }
    }
    let darcy_cfg = PinoConfig {
        grid: dgrid,
        in_channels: 1,
        out_channels: 1,
        width: 10,
        proj_width: 16,
        n_layers: 2,
        modes_x: 4,
        modes_y: 4,
        pad: 4,
        pad_mode: PadMode::Reflect,
        activation: PinoActivation::Gelu,
        append_grid: true,
        pde: PinoPde::Darcy2d { forcing },
        diff_method: DiffMethod::Hybrid,
        epochs: 160,
        lr: 5e-3,
        weight_decay: 1e-5,
        lbfgs_iters: 35,
        lambda_data: 1.0,
        lambda_pde: 0.05,
        lambda_ic: 0.0,
        lambda_bc: 5.0,
        relative_l2_data: true,
        seed: 42,
    };
    let d_meta = FieldMeta { name: "p".into(), unit: "Pa".into(), location: FieldLocation::Nodes, ..Default::default() };
    let darcy_model = PinoModel::train(&d_samples, darcy_cfg, d_meta).expect("train 2D Darcy PINO");

    let (a_test, u_test) = make_darcy(1.35, 0.12);
    let u_pred = darcy_model.predict(&a_test);
    let darcy_err = rel_l2(&u_pred, &u_test);
    measure("pino_darcy2d_unseen_rel_l2", darcy_err, 0.0);
    // 9-sample 2D Darcy operator interpolation on 12x12 grid: < 5%.
    assert!(darcy_err < 5e-2, "2D Darcy unseen prediction rel L2 = {darcy_err:.4e} >= 5e-2");

    // 3. `.omprom` file round-trip (save -> load + RomFile::Pino deserialization)
    let tmp_path = std::env::temp_dir().join(format!("omp_pino_darcy_test_{}.omprom", std::process::id()));
    let _cleanup = TempFileGuard(tmp_path.clone());
    darcy_model.save(&tmp_path).expect("save PINO .omprom");
    let loaded = PinoModel::load(&tmp_path).expect("load PINO .omprom");
    let u_loaded = loaded.predict(&a_test);
    let rt_diff = u_pred.iter().zip(&u_loaded).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    measure("pino_omprom_roundtrip_max_diff", rt_diff, 0.0);
    assert!(rt_diff < 1e-12, "PINO .omprom round-trip mismatch {rt_diff:.3e} >= 1e-12");
    assert!(matches!(read_gz_json(&tmp_path).expect("read RomFile"), RomFile::Pino(_)));

    // 4. C99 header export symbols and syntax hygiene
    let c99 = darcy_model.export_c99("darcy_pino");
    for needle in [
        "#ifndef DARCY_PINO_H",
        "#define DARCY_PINO_DIM 2",
        "#define DARCY_PINO_NX 12",
        "#define DARCY_PINO_NY 12",
        "#define DARCY_PINO_LAYERS 2",
        "static double darcy_pino_act(double x)",
        "static void darcy_pino_spectral_layer(",
        "static void darcy_pino_predict(",
        "#endif",
    ] {
        assert!(c99.contains(needle), "C99 PINO export missing `{needle}`");
    }
    assert!(!c99.contains("NaN") && !c99.contains("Infinity"), "C99 export contains non-finite literal");
    assert_eq!(c99.matches('{').count(), c99.matches('}').count(), "C99 export has unbalanced braces");
    let mut n_arrays = 0usize;
    let mut rest = c99.as_str();
    while let Some(pos) = rest.find("static const double ") {
        rest = &rest[pos + "static const double ".len()..];
        let open = rest.find('{').expect("array opening brace");
        let close = rest.find("};").expect("array closing brace");
        let body = &rest[open + 1..close];
        for tok in body.split(|ch: char| ch == ',' || ch.is_whitespace()).filter(|t| !t.is_empty()) {
            let v: f64 = tok.parse().unwrap_or_else(|_| panic!("invalid C double literal `{tok}`"));
            assert!(v.is_finite(), "non-finite C99 weight literal `{tok}`");
        }
        n_arrays += 1;
        rest = &rest[close + 2..];
    }
    assert!(n_arrays >= 10, "expected >= 10 static const weight arrays in C99 export, found {n_arrays}");

    // 5. Parametric PinoModel::from_snapshots + predict_from_params + RomBlock::from_rom_file (ctl_rom step)
    let snap_grid = PinoGrid::Grid1d { n: 16, domain: (0.0, 1.0), periodic: false };
    let sxs = snap_grid.coords_x();
    let exact_snap = |p1: f64, p2: f64| -> Vec<f64> { sxs.iter().map(|&x| p1 * x * (1.0 - x) + p2 * x).collect() };
    let mut set = SnapshotSet::new(
        16,
        FieldMeta { name: "T".into(), unit: "K".into(), location: FieldLocation::Nodes, ..Default::default() },
    );
    set.param_names = vec!["p1".into(), "p2".into()];
    set.param_units = vec!["K".into(), "K".into()];
    for &p1 in &[1.0_f64, 2.0, 3.0] {
        for &p2 in &[0.5_f64, 1.0, 1.5] {
            set.push(exact_snap(p1, p2), 0.0, vec![p1, p2], 0, vec![]).expect("push snapshot");
        }
    }
    let snap_cfg = PinoConfig {
        width: 12,
        proj_width: 16,
        n_layers: 2,
        modes_x: 5,
        modes_y: 0,
        pad: 4,
        pad_mode: PadMode::Reflect,
        activation: PinoActivation::Gelu,
        pde: PinoPde::None,
        epochs: 160,
        lr: 5e-3,
        lbfgs_iters: 40,
        seed: 42,
        ..Default::default()
    };
    let snap_model = PinoModel::from_snapshots(&set, snap_grid, snap_cfg).expect("PinoModel::from_snapshots");
    assert_eq!(snap_model.param_names(), &["p1".to_string(), "p2".to_string()]);
    assert_eq!(snap_model.bounds(), &[(1.0, 3.0), (0.5, 1.5)]);

    let q_params = [2.4, 0.85];
    let (snap_pred, _) = snap_model.predict_from_params(&q_params);
    let snap_err = rel_l2(&snap_pred, &exact_snap(q_params[0], q_params[1]));
    measure("pino_from_snapshots_rel_l2", snap_err, 0.0);
    // 9-snapshot parametric interpolation over bilinear family: < 5%.
    assert!(snap_err < 5e-2, "from_snapshots unseen params rel L2 = {snap_err:.4e} >= 5e-2");

    let mut blk = RomBlock::from_rom_file(RomFile::Pino(snap_model.to_file()), "4; 8; 12", false)
        .expect("RomBlock::from_rom_file(RomFile::Pino)");
    assert_eq!(blk.n_in, 2);
    assert_eq!(blk.out_names.len(), 3);
    let blk_out = blk.step(0.01, &q_params);
    for (k, &idx) in [4usize, 8, 12].iter().enumerate() {
        let d = (blk_out[k] - snap_pred[idx]).abs();
        assert!(d < 1e-12, "RomBlock probe {idx}: got {:.12e} vs {:.12e}", blk_out[k], snap_pred[idx]);
    }
}
