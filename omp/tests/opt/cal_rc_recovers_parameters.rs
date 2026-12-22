//! Calibration bench: a first-order thermal response (R, C unknown) is fitted to a noisy synthetic measurement of
//! T(t) = T_amb + P·R·(1 − exp(−t/(R·C))). Hidden truth R = 0.8 K/W, C = 45 J/K (τ = 36 s); every optimizer recovers it,
//! the 95 % confidence intervals are consistent with the residual noise and a time offset of the record is found.

use crate::common::measure;
use omp::daq::{DaqChannel, DaqFile, DaqFormat, DaqGroup};
use omp::opt::calibrate::*;

const R_TRUE: f64 = 0.8;
const C_TRUE: f64 = 45.0;
const P: f64 = 50.0;
const T_AMB: f64 = 298.15;

fn lcg(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn response(t: f64, r: f64, c: f64) -> f64 {
    T_AMB + P * r * (1.0 - (-t.max(0.0) / (r * c)).exp())
}

fn measurement(shift: f64) -> DaqFile {
    let mut st = 99u64;
    let t: Vec<f64> = (0..=180).map(|k| k as f64).collect();
    let y: Vec<f64> = t.iter().map(|&tt| response(tt - shift, R_TRUE, C_TRUE) + 0.08 * lcg(&mut st)).collect();
    let mut f = DaqFile::new(DaqFormat::Csv, "synthetic");
    f.groups.push(DaqGroup {
        name: "bench".into(),
        channels: vec![DaqChannel::new("T", "K", y).with_time(t)],
        props: Default::default(),
    });
    f
}

fn setup(method: CalMethod) -> CalSetup {
    let mut s = CalSetup::default();
    s.params = vec![
        CalParam::new("r_th", 0.1, 5.0).with_initial(0.3).log(),
        CalParam::new("c_th", 5.0, 300.0).with_initial(120.0).log(),
    ];
    s.channels = vec![CalChannel::new("T", "Chip.temperature")];
    s.method = method;
    s.max_evals = 400;
    s
}

fn model(p: &[f64]) -> Result<ModelTrace, String> {
    let t: Vec<f64> = (0..=360).map(|k| 0.5 * k as f64).collect();
    let y = t.iter().map(|&tt| response(tt, p[0], p[1])).collect();
    Ok(ModelTrace { time: t, channels: vec![y] })
}

#[test]
fn calibration_recovers_known_parameters() {
    let data = measurement(0.0);
    for method in [CalMethod::Auto, CalMethod::NelderMead, CalMethod::LbfgsB, CalMethod::LevenbergMarquardt] {
        let res =
            calibrate(&setup(method), &data, &mut |p| model(p), None).unwrap_or_else(|e| panic!("{method:?}: {e}"));
        let (r, c) = (res.params[0].value, res.params[1].value);
        assert!((r - R_TRUE).abs() < 0.03 * R_TRUE, "{method:?}: R = {r}");
        assert!((c - C_TRUE).abs() < 0.03 * C_TRUE, "{method:?}: C = {c}");
        assert!(res.nrmse_total < 5e-3, "{method:?}: NRMSE {}", res.nrmse_total);
        assert!(res.channels[0].r2 > 0.999);
    }
    // confidence intervals: positive, narrow, and (widened by 2) containing the truth
    let res = calibrate(&setup(CalMethod::Auto), &data, &mut |p| model(p), None).unwrap();
    for (fit, truth) in res.params.iter().zip([R_TRUE, C_TRUE]) {
        assert!(fit.std_err > 0.0 && fit.std_err < 0.05 * truth, "{}: std err {}", fit.name, fit.std_err);
        let half = 0.5 * (fit.ci_hi - fit.ci_lo);
        assert!((fit.value - truth).abs() < 2.0 * half, "{}: {} +- {half} misses {truth}", fit.name, fit.value);
        assert!(fit.ci_lo < fit.value && fit.value < fit.ci_hi);
    }
    assert!(res.dof > 100);
    // R and C are correlated through the time constant, not independent
    assert!(res.correlation.len() == 2 && res.correlation[0][1].abs() > 0.1, "{:?}", res.correlation);
    // applying the result writes the case parameters
    let mut p = omp::model::Project::default();
    res.apply_to_project(&mut p);
    assert_eq!(p.cases.params.len(), 2);
}

#[test]
fn time_aligned_objective_finds_the_record_offset() {
    // the record starts 3 s after the model's time zero: the measured response is the model delayed by 3 s
    let data = measurement(3.0);
    let mut s = setup(CalMethod::Auto);
    s.max_time_shift = Some(8.0);
    let res = calibrate(&s, &data, &mut |p| model(p), None).unwrap();
    let off = res.time_offset.as_ref().expect("time offset fitted");
    // sign convention (calibrate.rs residuals): the measurement at t is compared with the model at t - offset, and the
    // record is the model delayed by 3 s, so the fitted offset is +3 s (a wrong-way shift would give -3 s)
    measure("time_offset_s", off.value, 3.0);
    measure("time_offset_std_err_s", off.std_err, f64::NAN);
    measure("time_shift_R", res.params[0].value, R_TRUE);
    measure("time_shift_C", res.params[1].value, C_TRUE);
    // Observed: offset 2.9897 s (error 0.010 s, standard error 0.0147 s), R and C within 2.6e-4 and 2.0e-4 of the truth.
    // The offset bound is 3.4 standard errors; R and C are bounded at 1e-3 (the record carries measurement noise).
    assert!((off.value - 3.0).abs() < 0.05, "time offset {} s, expected +3 s", off.value);
    assert!(off.std_err > 0.0 && off.std_err < 0.03, "time offset standard error {} s", off.std_err);
    assert!((res.params[0].value - R_TRUE).abs() < 1e-3 * R_TRUE, "R = {}", res.params[0].value);
    assert!((res.params[1].value - C_TRUE).abs() < 1e-3 * C_TRUE, "C = {}", res.params[1].value);
}
