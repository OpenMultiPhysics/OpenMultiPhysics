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
    vec![ChannelInfo::new("Plant | temperature", "K"), ChannelInfo::new("Plant | input", "-"), ChannelInfo::new("Other | x", "")]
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
    let mut sys = ReducedSystem::linear("lag", DMat::from_rows(&[vec![-1.0]]).unwrap(), DMat::from_rows(&[vec![1.0]]).unwrap(), TimeMode::Continuous { max_step: 0.01 });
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
    for _ in 0..100 {
        a.plant_sample(&[0.0, 2.0, 0.0]);
        t += dt;
        a.measure(0, 2.0 * (1.0 - f64::exp(-t)), None);
        a.step(dt);
    }
    let est = a.estimate();
    let truth = 2.0 * (1.0 - f64::exp(-t));
    assert!((est[0] - truth).abs() < 0.03, "UKF mean {} vs {truth}", est[0]);
    // estimates: state, its std, then the ROM output
    assert_eq!(a.estimate_info().len(), 3);
    assert!((est[2] - est[0]).abs() < 1e-12);
}

#[test]
fn config_errors_name_the_problem() {
    let bad = AssimConfig::parse(r#"{"filter": "kf", "model": {"kind": "linear", "f": [[1.0]], "h": [[1.0]], "dt": 0.1}, "measured": ["Nope | x"], "r": [1.0]}"#).unwrap();
    let e = omp::stream::assim::from_config(&bad, &outputs()).err().unwrap();
    assert!(e.contains("Nope | x"), "{e}");
    let bad = AssimConfig::parse(r#"{"filter": "kf", "model": {"kind": "linear", "f": [[1.0]], "h": [[1.0]], "dt": 0.1}, "measured": ["Other | x"], "r": [1.0, 2.0]}"#).unwrap();
    assert!(omp::stream::assim::from_config(&bad, &outputs()).is_err());
}
