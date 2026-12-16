//! On a linear-Gaussian benchmark (damped oscillator x = [position, velocity], 2nd-order Taylor
//! discretization, Δt = 0.1 s, position measured with σ = 0.05 m, 50 cycles) the Kalman filter is the
//! exact posterior. The UKF must equal it to round-off (sigma points integrate linear maps exactly); the
//! stochastic EnKF (2000 members) and the ETKF (400 members) must agree with it within their Monte Carlo
//! error (prototype: mean error 0.008 / 0.001 at 500 members against posterior std 0.03 / 0.08).

use omp::assimilate::{DMat, EnKf, EnKfOptions, EnKfVariant, Filter, Kalman, LinearModel, Ukf, UkfOptions};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

fn model() -> LinearModel {
    let (dt, w, z) = (0.1_f64, 1.0_f64, 0.1_f64);
    let ac = DMat::from_rows(&[vec![0.0, 1.0], vec![-w * w, -2.0 * z * w]]).unwrap();
    let f = DMat::identity(2).add(&ac.scale(dt)).add(&ac.matmul(&ac).scale(0.5 * dt * dt));
    LinearModel {
        f,
        g: DMat::zeros(2, 0),
        h: DMat::from_rows(&[vec![1.0, 0.0]]).unwrap(),
        q: DMat::diag(&[1e-4, 1e-3]),
        dt_model: dt,
    }
}

fn measurements(m: &LinearModel) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut x = vec![1.2, -0.1];
    let mut ys = vec![];
    for _ in 0..50 {
        x = m.f.matvec(&x);
        x[0] += 1e-2 * rng.sample::<f64, _>(StandardNormal);
        x[1] += 1e-3_f64.sqrt() * rng.sample::<f64, _>(StandardNormal);
        ys.push(x[0] + 0.05 * rng.sample::<f64, _>(StandardNormal));
    }
    ys
}

fn run(f: &mut dyn Filter, ys: &[f64]) {
    for y in ys {
        f.predict(0.1);
        f.update(&[*y], &[0.05 * 0.05]).unwrap();
    }
}

#[test]
fn ensemble_and_unscented_filters_match_kalman() {
    let m = model();
    let ys = measurements(&m);
    let x0 = vec![1.0, 0.0];
    let p0 = DMat::diag(&[0.1, 0.1]);
    let mut kf = Kalman::new(m.clone(), x0.clone(), p0.clone()).unwrap();
    run(&mut kf, &ys);
    let (mk, pk) = (kf.mean().to_vec(), kf.covariance());
    let sk = [pk.at(0, 0).sqrt(), pk.at(1, 1).sqrt()];
    println!("KF: mean {mk:?}, std {sk:?}");

    let mut ukf = Ukf::new(Box::new(m.clone()), x0.clone(), p0.clone(), UkfOptions::default()).unwrap();
    run(&mut ukf, &ys);
    let du = (0..2).map(|i| (ukf.mean()[i] - mk[i]).abs()).fold(0.0, f64::max);
    let dp = ukf.covariance().sub(&pk).max_abs();
    println!("UKF: mean diff {du:.2e}, covariance diff {dp:.2e}");
    assert!(du < 1e-7 && dp < 1e-9, "UKF must equal the Kalman filter on a linear model");

    for (variant, ne, tol) in [(EnKfVariant::Stochastic, 2000, 0.3), (EnKfVariant::Etkf, 400, 0.2)] {
        let opts = EnKfOptions { n_ens: ne, variant, inflation: 1.0, seed: 3, localization: None };
        let mut en = EnKf::new(Box::new(m.clone()), &x0, &p0, opts).unwrap();
        run(&mut en, &ys);
        let pe = en.covariance();
        for i in 0..2 {
            let err = (en.mean()[i] - mk[i]).abs() / sk[i];
            let sr = (pe.at(i, i).sqrt() / sk[i] - 1.0).abs();
            println!("{variant:?} N = {ne}: component {i}: |mean - KF| / std = {err:.3}, std ratio - 1 = {sr:.3}");
            assert!(err < tol, "{variant:?}: mean of component {i} is {err} posterior std from the Kalman mean");
            assert!(sr < 0.25, "{variant:?}: std of component {i} differs by {sr} from the Kalman std");
        }
    }
}
