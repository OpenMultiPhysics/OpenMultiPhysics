//! spring mass cases have expected periods.

mod common;
use common::*;

#[test]
fn spring_mass_cases_have_expected_periods() {
    let p = demo("Spring-mass");
    for (case, k) in [(0usize, 2000.0), (2, 15000.0)] {
        let r = run(&p, case);
        // free vibration after the bump (t > 0.6 s): count zero crossings of z − mean
        let z = channel(&r, "Mass", "position z");
        let pts: Vec<(f64, f64)> = r.time.iter().cloned().zip(z).filter(|(t, _)| *t > 0.6).collect();
        let mean = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
        let cross: Vec<f64> = pts.windows(2).filter(|w| (w[0].1 - mean) * (w[1].1 - mean) < 0.0).map(|w| w[0].0).collect();
        let period = 2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64;
        let exact = 2.0 * std::f64::consts::PI * (10.0 / k as f64).sqrt();
        assert!((period - exact).abs() / exact < 0.05, "case {case}: {period} vs {exact}");
    }
}
