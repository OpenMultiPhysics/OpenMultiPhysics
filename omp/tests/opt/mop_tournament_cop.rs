//! Surrogate tournament (Most & Will 2008, 2011): the tournament picks the true model class on synthetic data and the
//! cross-validated R² (CV R²) reflects the information content.
//!
//! * noiseless linear response of 3 of 5 inputs: linear polynomial wins (ties go to the simplest model), `CV R² = 1`,
//!   the two inert inputs are filtered (importance exactly 0); the CV R² importance is the loss of cross-validated CV R² when an input is
//!   removed, which for independent uniform inputs is the variance share `a_i^2 / sum a_j^2` = 9 : 4 : 0.64 of 13.64 (0.66, 0.29, 0.05)
//!   inflated by the cross-validation penalty of the reduced model (PRESS factor about 1 + p / n, 60 points): about 0.73, 0.32, 0.05,
//!   so the shares are not normalized and sum to about 1.1 (python, 200 random designs: 0.318 +- 0.057, 0.730 +- 0.104, 0.052 +- 0.010);
//! * noiseless quadratic response `6 (x1 - 1/2)^2 + 4 (x1 - 1/2)(x2 - 1/2) - x3` (linear regression explains about 20 %): a polynomial of degree 2 wins with `CV R² = 1`;
//! * smooth non-polynomial response `sin(2 pi x1) + 0.3 cos(3 pi x2)`: a non-regression model (Kriging / GP / RBF / MLS / PCE)
//!   wins with `CV R² > 0.98` and the meta-model predicts held-out points within 0.05;
//! * noisy response `x1 + e`, `e ~ N(0, 0.5^2)`: `CV R² = Var(x1) / (Var(x1) + 0.25) = 0.25` (not 1).

use omp::opt::mc::sample_unit;
use omp::opt::mop::{Mop, MopModelKind, MopSettings};
use omp::opt::schema::McSampler;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

fn names(d: usize) -> Vec<String> {
    (0..d).map(|i| format!("x{}", i + 1)).collect()
}

#[test]
fn mop_picks_linear_polynomial_for_linear_data_and_filters_inert_inputs() {
    let u = sample_unit(McSampler::Sobol, 60, 5, 3);
    let y: Vec<f64> = u.iter().map(|x| 1.0 + 2.0 * x[0] - 3.0 * x[1] + 0.8 * x[2]).collect();
    let mop = Mop::fit(&u, &y, &names(5), &MopSettings::default()).unwrap();
    let r = mop.result();
    assert_eq!(
        mop.model_kind(),
        MopModelKind::Linear,
        "winner {:?}, tournament {:?}",
        r.best_model,
        r.tournament.iter().map(|t| (t.model, t.cop)).collect::<Vec<_>>()
    );
    assert!(mop.cop() > 0.999999, "CV R² {}", mop.cop());
    assert_eq!(r.selected_inputs, vec![0, 1, 2], "selected {:?}", r.selected_names);
    assert_eq!(r.cop_importance[3], 0.0);
    assert_eq!(r.cop_importance[4], 0.0);
    let imp = &r.cop_importance;
    assert!(imp[1] > imp[0] && imp[0] > imp[2], "importance {imp:?}");
    // population shares 0.66 / 0.29 plus the cross-validation penalty (0.73 / 0.32 on average, spread 0.10 / 0.06 over designs)
    assert!((imp[1] - 0.73).abs() < 0.2 && (imp[0] - 0.32).abs() < 0.12 && imp[2] < 0.12, "importance {imp:?}");
    let sum: f64 = imp.iter().sum();
    assert!(
        sum > 0.95 && sum < 1.35,
        "sum of the CV R² losses {sum} (variance shares sum to 1, the CV penalty adds ~10 %)"
    );
    // exact prediction anywhere in the sampled box
    let x = [0.3, 0.8, 0.1, 0.9, 0.5];
    assert!((mop.predict(&x) - (1.0 + 0.6 - 2.4 + 0.08)).abs() < 1e-6, "prediction {}", mop.predict(&x));
}

#[test]
fn mop_picks_quadratic_polynomial_for_quadratic_data_with_interaction() {
    let u = sample_unit(McSampler::Sobol, 80, 4, 5);
    let y: Vec<f64> =
        u.iter().map(|x| 1.0 + 6.0 * (x[0] - 0.5).powi(2) + 4.0 * (x[0] - 0.5) * (x[1] - 0.5) - x[2]).collect();
    let mop = Mop::fit(&u, &y, &names(4), &MopSettings::default()).unwrap();
    let r = mop.result();
    assert_eq!(
        mop.model_kind(),
        MopModelKind::Quadratic,
        "winner {:?}, tournament {:?}",
        r.best_model,
        r.tournament.iter().map(|t| (t.model, t.cop)).collect::<Vec<_>>()
    );
    assert!(mop.cop() > 0.999999, "CV R² {}", mop.cop());
    assert_eq!(r.selected_inputs, vec![0, 1, 2], "selected {:?}", r.selected_names);
    // the linear polynomial is clearly worse
    let lin = r.tournament.iter().find(|t| t.model == MopModelKind::Linear).unwrap();
    assert!(lin.cop < 0.5, "linear CV R² {}", lin.cop);
}

#[test]
fn mop_picks_a_smooth_non_polynomial_model_for_sinusoidal_data() {
    let f = |x: &[f64]| (2.0 * std::f64::consts::PI * x[0]).sin() + 0.3 * (3.0 * std::f64::consts::PI * x[1]).cos();
    let u = sample_unit(McSampler::Sobol, 100, 3, 9);
    let y: Vec<f64> = u.iter().map(|x| f(x)).collect();
    let mop = Mop::fit(&u, &y, &names(3), &MopSettings::default()).unwrap();
    let r = mop.result();
    assert!(!mop.model_kind().is_polynomial(), "winner {:?} is a polynomial regression", r.best_model);
    assert!(mop.cop() > 0.98, "CV R² {} for {:?}", mop.cop(), r.best_model);
    assert_eq!(r.selected_inputs, vec![0, 1], "selected {:?}", r.selected_names);
    // held-out prediction
    let test = sample_unit(McSampler::Sobol, 200, 3, 77);
    let rmse = (test.iter().map(|x| (mop.predict(x) - f(x)).powi(2)).sum::<f64>() / test.len() as f64).sqrt();
    assert!(rmse < 0.05, "held-out RMSE {rmse} ({:?})", r.best_model);
}

#[test]
fn cop_reflects_the_noise_level() {
    let n = 200;
    let u = sample_unit(McSampler::Sobol, n, 2, 13);
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let y: Vec<f64> = u.iter().map(|x| x[0] + 0.5 * rng.sample::<f64, _>(StandardNormal)).collect();
    let mop = Mop::fit(&u, &y, &names(2), &MopSettings::default()).unwrap();
    // exact CV R² = (1/12) / (1/12 + 1/4) = 0.25; cross-validated sampling error ~ 0.05, selection bias upwards
    assert!(mop.cop() > 0.10 && mop.cop() < 0.45, "CV R² {} for a response with 75 % noise variance", mop.cop());
    assert!(mop.result().selected_inputs.contains(&0));
    assert!(mop.result().cop_importance[0] > 0.1);
}
