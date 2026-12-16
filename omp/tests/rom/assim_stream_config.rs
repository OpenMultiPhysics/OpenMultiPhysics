//! `omp-stream --assimilate`: the JSON filter configuration builds a Kalman filter on a linear model and a UKF on a
//! reduced dynamical system, binds the measured and input channels to the plant outputs by name, and the stream
//! assimilator converges to the true state.
//!
//! Linear model: a random walk observed directly, x ← x, y = x, Q = q dt, R = r. The steady Kalman gain of the
//! scalar filter is K = P⁻/(P⁻ + r) with P⁻ = P + q dt and P = (1 − K) P⁻ (Riccati: P² + q dt P − q dt r = 0), and
//! a constant measurement c pulls the mean to c; after 200 updates of y = 3 the mean is 3 to 1e-6.
//! ROM model: dx/dt = −x + u, y = x (τ = 1 s), driven through the input channel by u = 2: the UKF mean follows the
//! measured x = 2 (1 − e^{−t}) to the measurement noise.

use omp::assimilate::config::AssimConfig;
use omp::rom::io::RomFile;
use omp::rom::linalg::DMat;
use omp::rom::{ReducedSystem, TimeMode};
use omp::stream::ChannelInfo;

fn outputs() -> Vec<ChannelInfo> {
    vec![
        ChannelInfo::new("Plant | temperature", "K"),
        ChannelInfo::new("Plant | input", "-"),
        ChannelInfo::new("Other | x", ""),
    ]
}

#[test]
fn kalman_from_config_tracks_a_constant_measurement() {
    let cfg = AssimConfig::parse(
        r#"{"filter": "kf", "model": {"kind": "linear", "f": [[1.0]], "h": [[1.0]], "dt": 0.1},
            "measured": ["plant | Temperature"], "r": [0.04], "q": [0.01], "p0": [100.0], "names": ["T"]}"#,
    )
    .unwrap();
    let mut a = omp::stream::assim::from_config(&cfg, &outputs()).unwrap();
    let info = a.estimate_info();
    assert_eq!(info.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), vec!["T", "T std"]);
    for _ in 0..200 {
        assert!(a.measure(0, 3.0, None));
        a.step(0.1);
    }
    let est = a.estimate();
    assert!((est[0] - 3.0).abs() < 1e-6, "mean {}", est[0]);
    // steady covariance from the scalar Riccati equation P² + q dt P − q dt r = 0
    let (qd, r): (f64, f64) = (0.01 * 0.1, 0.04);
    let p = 0.5 * (-qd + (qd * qd + 4.0 * qd * r).sqrt());
    assert!((est[1] - p.sqrt()).abs() < 1e-6 * p.sqrt().max(1.0), "std {} vs {}", est[1], p.sqrt());
    assert_eq!(a.updates(), 200);
    // a channel that is not measured is ignored
    assert!(!a.measure(2, 1.0, None));
}

#[test]
fn ukf_on_a_rom_with_an_input_channel() {
    let mut sys = ReducedSystem::linear(
        "lag",
        DMat::from_rows(&[vec![-1.0]]).unwrap(),
        DMat::from_rows(&[vec![1.0]]).unwrap(),
        TimeMode::Continuous { max_step: 0.01 },
    );
    sys.outputs.names = vec!["x".into()];
    let data = serde_json::to_value(RomFile::System(sys)).unwrap();
    let cfg = AssimConfig::parse(
        &serde_json::json!({
            "filter": "ukf", "model": {"kind": "rom", "data": data},
            "measured": ["Plant | temperature"], "inputs": ["Plant | input"], "r": [1e-4], "q": [1e-6], "p0": [1.0]
        })
        .to_string(),
    )
    .unwrap();
    let mut a = omp::stream::assim::from_config(&cfg, &outputs()).unwrap();
    assert_eq!(a.input_channels(), &[1]);
    let dt = 0.05;
    let mut t = 0.0;
    let mut max_err: f64 = 0.0;
    for _ in 0..100 {
        a.plant_sample(&[0.0, 2.0, 0.0]);
        t += dt;
        let truth_t = 2.0 * (1.0 - f64::exp(-t));
        a.measure(0, truth_t, None);
        a.step(dt);
        let est = a.estimate();
        max_err = max_err.max((est[0] - truth_t).abs());
    }
    let est = a.estimate();
    let truth = 2.0 * (1.0 - f64::exp(-t));
    assert!(max_err < 1e-6, "UKF noise-free max trajectory residual {max_err:.3e} >= 1e-6");
    assert!(
        (est[0] - truth).abs() < 1e-6,
        "UKF noise-free mean {} vs {truth} (err {:.3e})",
        est[0],
        (est[0] - truth).abs()
    );
    // estimates: state, its std, then the ROM output
    assert_eq!(a.estimate_info().len(), 3);
    assert!((est[2] - est[0]).abs() < 1e-12);
}

#[test]
fn ukf_on_a_rom_with_noisy_measurements_verifies_nis_and_variance_reduction() {
    let mut sys = ReducedSystem::linear(
        "lag",
        DMat::from_rows(&[vec![-1.0]]).unwrap(),
        DMat::from_rows(&[vec![1.0]]).unwrap(),
        TimeMode::Continuous { max_step: 0.01 },
    );
    sys.outputs.names = vec!["x".into()];
    let data = serde_json::to_value(RomFile::System(sys)).unwrap();
    let r_var = 0.0025_f64; // sigma = 0.05
    let q_dens = 1e-6_f64;
    let p0 = 1.0_f64;
    let cfg = AssimConfig::parse(
        &serde_json::json!({
            "filter": "ukf", "model": {"kind": "rom", "data": data},
            "measured": ["Plant | temperature"], "inputs": ["Plant | input"],
            "r": [r_var], "q": [q_dens], "x0": [1.0], "p0": [p0]
        })
        .to_string(),
    )
    .unwrap();
    let mut a = omp::stream::assim::from_config(&cfg, &outputs()).unwrap();

    // Deterministic xorshift64* + Box-Muller Gaussian noise (zero mean, sigma = 0.05).
    let mut state = 0x5EED_CAFE_1234_5678u64;
    let mut next_u = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (bits >> 11) as f64 / ((1u64 << 53) as f64)
    };
    let sigma = r_var.sqrt();
    let dt = 0.05_f64;
    let decay = (-dt).exp();
    let step_u = 2.0 * (1.0 - decay);
    let mut t = 0.0;
    let mut nis_sum = 0.0;
    let mut post_sq = 0.0;
    let mut raw_sq = 0.0;
    let mut n_eval = 0usize;

    for k in 0..200 {
        let prev = a.estimate();
        let x_pred = decay * prev[0] + step_u;
        let p_pred = decay * decay * prev[1] * prev[1] + q_dens * dt;

        let u1 = next_u().max(1e-15);
        let u2 = next_u();
        let noise = sigma * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();

        a.plant_sample(&[0.0, 2.0, 0.0]);
        t += dt;
        let truth = 2.0 * (1.0 - (-t).exp());
        let y = truth + noise;
        a.measure(0, y, None);
        a.step(dt);

        if k >= 20 {
            let nu = y - x_pred;
            let s_innov = p_pred + r_var;
            nis_sum += (nu * nu) / s_innov;
            let post = a.estimate();
            post_sq += (post[0] - truth).powi(2);
            raw_sq += (y - truth).powi(2);
            n_eval += 1;
        }
    }

    let mean_nis = nis_sum / n_eval as f64;
    let post_rmse = (post_sq / n_eval as f64).sqrt();
    let raw_rmse = (raw_sq / n_eval as f64).sqrt();
    let final_var = a.estimate()[1].powi(2);

    // Chi-squared innovation consistency: E[nu^2 / S] = 1 for a calibrated scalar filter.
    assert!((0.6..=1.5).contains(&mean_nis), "UKF mean NIS = {mean_nis:.4} outside consistent range [0.6, 1.5]");
    // Posterior estimate must substantially reduce noise relative to raw measurements.
    assert!(
        post_rmse < 0.01 && post_rmse < 0.25 * raw_rmse,
        "UKF posterior RMSE {post_rmse:.5} did not sufficiently beat raw RMSE {raw_rmse:.5}"
    );
    // Posterior variance must drop far below both prior p0 and single-measurement variance r.
    assert!(
        final_var < 0.05 * r_var && final_var < 1e-4 * p0,
        "UKF posterior variance {final_var:.3e} did not shrink below 0.05*r ({:.3e})",
        0.05 * r_var
    );
}

#[test]
fn config_errors_name_the_problem() {
    let bad = AssimConfig::parse(r#"{"filter": "kf", "model": {"kind": "linear", "f": [[1.0]], "h": [[1.0]], "dt": 0.1}, "measured": ["Nope | x"], "r": [1.0]}"#).unwrap();
    let e = omp::stream::assim::from_config(&bad, &outputs()).err().unwrap();
    assert!(e.contains("Nope | x"), "{e}");
    let bad = AssimConfig::parse(r#"{"filter": "kf", "model": {"kind": "linear", "f": [[1.0]], "h": [[1.0]], "dt": 0.1}, "measured": ["Other | x"], "r": [1.0, 2.0]}"#).unwrap();
    assert!(omp::stream::assim::from_config(&bad, &outputs()).is_err());
}
