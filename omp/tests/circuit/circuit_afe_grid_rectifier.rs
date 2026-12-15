//! Three-phase Active Front-End (AFE) PWM rectifier example (`el_afe_grid_rectifier`).
//!
//! Checks:
//! - PLL locks to the 60 Hz grid sensed on pins `a`, `b`, `c` against neutral `n` (within 0.2 Hz) and
//!   tracks grid d-axis peak voltage E = 480 * sqrt(2/3) = 391.92 V (within 0.5 %).
//! - DC-link voltage regulates to 800 V before the step (window [0.03, 0.049] s) and 750 V after the
//!   step (window [0.09, 0.12] s), within 1.0 V.
//! - Unity power factor (|i_q| < 1.5 A) and d-axis active current matches power balance
//!   1.5 * E * i_d = V_dc^2 / R_load + 1.5 * R_f * i_d^2 within 1 %.

use crate::common::*;

fn mean_win(t: &[f64], y: &[f64], t0: f64, t1: f64) -> f64 {
    let vals: Vec<f64> = t.iter().zip(y.iter()).filter(|&(ti, _)| *ti >= t0 && *ti <= t1).map(|(_, &yi)| yi).collect();
    vals.iter().sum::<f64>() / vals.len() as f64
}

fn id_power_balance(v_dc: f64, r_load: f64, r_f: f64, e_pk: f64) -> f64 {
    let p_load = v_dc * v_dc / r_load;
    let mut id = p_load / (1.5 * e_pk);
    for _ in 0..20 {
        id = (p_load + 1.5 * r_f * id * id) / (1.5 * e_pk);
    }
    id
}

#[test]
fn afe_grid_rectifier_example_tracks_dc_link_and_pf() {
    let p = demo_id("el_afe_grid_rectifier");
    let r = run(&p, 0);
    let t = &r.time;

    let vdc = channel(&r, "Cdc", "voltage");
    let id = channel(&r, "AFE_Ctrl", "id");
    let iq = channel(&r, "AFE_Ctrl", "iq");
    let f_pll = channel(&r, "AFE_Ctrl", "grid frequency (PLL)");
    let ed = channel(&r, "AFE_Ctrl", "grid voltage d");

    let e_pk = 480.0 * (2.0_f64 / 3.0).sqrt();
    let v_pre = mean_win(t, &vdc, 0.03, 0.049);
    let v_post = mean_win(t, &vdc, 0.09, 0.12);
    close(v_pre, 800.0, 1.0, "DC link before step (800 V)");
    close(v_post, 750.0, 1.0, "DC link after step (750 V)");

    let id_pre = mean_win(t, &id, 0.03, 0.049);
    let id_post = mean_win(t, &id, 0.09, 0.12);
    assert_rel_close(id_pre, id_power_balance(800.0, 32.0, 0.01, e_pk), 0.01, "d-axis current at 800 V");
    assert_rel_close(id_post, id_power_balance(750.0, 32.0, 0.01, e_pk), 0.01, "d-axis current at 750 V");

    let iq_post = mean_win(t, &iq, 0.09, 0.12);
    close(iq_post, 0.0, 1.5, "unity power factor q-axis current");

    let f_mean = mean_win(t, &f_pll, 0.09, 0.12);
    close(f_mean, 60.0, 0.2, "PLL frequency lock");
    let ed_mean = mean_win(t, &ed, 0.09, 0.12);
    assert_rel_close(ed_mean, e_pk, 0.005, "PLL d-axis grid voltage");
}
