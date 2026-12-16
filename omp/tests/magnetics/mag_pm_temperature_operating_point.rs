//! Permanent magnet in a 0D circuit with a temperature on its `heat` interface. The magnet (B_r = 1.2 T at 25 C,
//! alpha_Br = -0.0012 1/K, mu_rec = 1.05, l_m = 10 mm, A = 4 cm^2) drives a 2 mm air gap of the same area, so
//!   B_m = B_r(T) / (1 + mu_rec g / l_m),   B_r(T) = B_r (1 + alpha_Br (T - 25 C)),
//!   H_m = (B_m - B_r(T)) / (mu0 mu_rec),   Phi = B_m A.
//! The temperature source holds 25 C and steps to 100 C at 5 ms; the magnet takes the new temperature from the thermal
//! network after that step (one exchange step later). Checked: B_m, H_m and the series flux probe before and after the
//! step, the demagnetization flag, and reversed polarity (the magnet wired the other way around the loop).
//!
//! Tolerance: the operating point is algebraic (no time stepping), so it agrees with the formula to 1e-6.

use crate::common::*;
use omp::mag::MU0;

const BR: f64 = 1.2;
const ALPHA: f64 = -0.0012;
const MU_REC: f64 = 1.05;
const LM: f64 = 0.01;
const GAP: f64 = 2e-3;
const AREA: f64 = 4e-4;

fn operating_point(t_c: f64) -> (f64, f64) {
    let br = BR * (1.0 + ALPHA * (t_c - 25.0));
    let bm = br / (1.0 + MU_REC * GAP / LM);
    (bm, (bm - br) / (MU0 * MU_REC))
}

fn at(r: &CaseResult, t: f64) -> usize {
    r.time.iter().position(|&x| x >= t - 1e-12).expect("sample")
}

#[test]
fn magnet_operating_point_follows_temperature_on_heat_interface() {
    let p = demo_id("mag_pm_circuit_0d");
    let r = run(&p, 0);
    let (b_cold, h_cold) = operating_point(25.0);
    let (b_hot, h_hot) = operating_point(100.0);
    let bm = channel(&r, "Magnet", "flux density");
    let hm = channel(&r, "Magnet", "field");
    let phi = channel(&r, "Probe", "flux");
    let dem = channel(&r, "Magnet", "demagnetized");

    // Step completes at 0.0051 s -> t = 0.0051 s must already reflect 100 C (no 2-step lag).
    for (t, b, h) in [
        (0.002, b_cold, h_cold),
        (0.0050, b_cold, h_cold),
        (0.0051, b_hot, h_hot),
        (0.0060, b_hot, h_hot),
        (0.0099, b_hot, h_hot),
    ] {
        let k = at(&r, t);
        assert_rel_close(bm[k], b, 1e-6, &format!("B_m at t = {t}"));
        assert_rel_close(hm[k], h, 1e-6, &format!("H_m at t = {t}"));
        assert_rel_close(phi[k], b * AREA, 1e-6, &format!("probe flux at t = {t}"));
    }
    assert!(dem.iter().all(|&x| x == 0.0), "the operating point is far from H_cj, no demagnetization");
    assert!(bm[at(&r, 0.0099)] < bm[at(&r, 0.002)], "a hotter magnet gives less flux (alpha_Br < 0)");

    // Magnet wired the other way around the loop: the flux reverses, its magnitude does not change.
    let mut rev = p.clone();
    let magnet = rev.components.iter().find(|c| c.name == "Magnet").unwrap().id;
    for c in rev.connections.iter_mut() {
        for e in [&mut c.a, &mut c.b] {
            if e.comp == magnet {
                match e.interface.as_str() {
                    "a" => e.interface = "b".into(),
                    "b" => e.interface = "a".into(),
                    _ => {}
                }
            }
        }
    }
    let rr = run(&rev, 0);
    let (pr, k) = (channel(&rr, "Probe", "flux"), at(&rr, 0.002));
    assert_rel_close(pr[k], -b_cold * AREA, 1e-6, "probe flux with reversed magnet");
    assert_rel_close(pr[at(&rr, 0.0099)], -b_hot * AREA, 1e-6, "probe flux, hot, reversed magnet");
}
