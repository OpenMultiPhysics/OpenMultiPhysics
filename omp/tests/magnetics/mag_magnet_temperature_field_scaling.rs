//! Permanent-magnet field in a 2D magnetostatic domain with a temperature on the magnet's `heat` interface. A 20 x 10 mm
//! magnet (B_r = 1.2 T at 25 C, alpha_Br = -0.0012 1/K, mu_rec = 1.05) magnetized along +y sits in air. Without iron and
//! with a constant recoil permeability the problem is linear in B_r, so every field value scales with
//!   B_r(T) = B_r (1 + alpha_Br (T - 25 C)):   hot / cold = 1 - 0.0012 * 75 = 0.91   at 100 C.
//! The temperature source holds 25 C and steps to 100 C at 0.5 s; the magnet takes the new temperature from the
//! thermal network some steps later. Checked: the ratio of the probe flux density at the magnet centre and of the
//! magnet's mean flux density between the cold and the hot state, that nothing changes before the step, and
//! that the demagnetization margin falls when the magnet is hot (H_cj(T) = H_cj (1 + alpha_Hcj (T - 25 C)) falls by 41%
//! while the self-demagnetizing field of this open magnet does not).
//!
//! Tolerance: the scaling is exact for a linear problem, so the ratio agrees to 1e-6 (the same mesh and matrix, only
//! the right-hand side changes).

use crate::common::*;

fn at(r: &CaseResult, t: f64) -> usize {
    r.time.iter().position(|&x| x >= t - 1e-9).expect("sample")
}

#[test]
fn magnet_field_scales_with_remanence_at_temperature_step() {
    let r = run(&demo_id("mag_magnet_temperature_2d"), 0);
    let by = channel(&r, "Centre", "By");
    let mean_b = channel(&r, "Magnet", "mean B");
    let margin = channel(&r, "Magnet", "demag margin");
    let ratio = 1.0 - 0.0012 * (100.0 - 25.0);

    let (cold, hot_first, hot) = (at(&r, 0.4), at(&r, 0.6), at(&r, 0.9));
    assert!(by[cold] > 0.1, "the magnet must produce a field at its centre: B_y = {} T", by[cold]);
    for k in 0..=at(&r, 0.5) {
        assert!(
            (by[k] - by[0]).abs() < 1e-9 * by[0].abs(),
            "t = {}: B_y changed before the temperature step",
            r.time[k]
        );
    }
    // Step completes at 0.51 s -> the very first sample at t = 0.6 s must already reflect 100 C (no 2-step lag).
    assert_rel_close(by[hot_first] / by[cold], ratio, 1e-6, "hot / cold centre field at first step after 0.51 s");
    assert_rel_close(
        mean_b[hot_first] / mean_b[cold],
        ratio,
        1e-6,
        "hot / cold mean magnet flux density at first step after 0.51 s",
    );
    assert_rel_close(by[hot] / by[cold], ratio, 1e-6, "hot / cold centre field");
    assert_rel_close(mean_b[hot] / mean_b[cold], ratio, 1e-6, "hot / cold mean magnet flux density");
    assert!(margin[cold] > 0.0, "the cold magnet must be safe against demagnetization: margin {} %", margin[cold]);
    assert!(
        margin[hot] < margin[cold],
        "a hot magnet has less demagnetization margin: {} % vs {} %",
        margin[hot],
        margin[cold]
    );
}
