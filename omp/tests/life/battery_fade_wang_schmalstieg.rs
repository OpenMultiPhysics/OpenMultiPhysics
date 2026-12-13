//! Li-ion capacity fade. Cycle fade by Wang et al. (2011): Q_cyc[%] = B(c) exp[(-31700 + 370.3 c) / (R T)] Ah^0.55;
//! calendar fade (Schmalstieg-type) Q_cal[%] = (7.543 V - 23.75) 1e6 exp(-6976 / T) 100 t_d^0.75.
//! * 2C at 298.15 K: K = 0.0816442, Q(2000 Ah) = 5.339392 %; 1C: K = 0.0918258.
//! * 4.0 V at 298.15 K: alpha = 0.0442806 %/day^0.75, Q(365 d) = 3.697714 %.
//! * Repeats to end of life: 1 r^0.55 = 20 gives r = 20^(1/0.55) = 232.0113.
//! * Stepping the state reproduces the closed form for a constant load (equivalent-throughput formulation).

use crate::common::*;
use omp::life::battery::*;

#[test]
fn wang_cycle_law() {
    assert!(rel(wang_k(2.0, 298.15), 0.081644191121383) < 1e-9);
    assert!(rel(wang_k(2.0, 298.15) * 2000f64.powf(0.55), 5.339391776785101) < 1e-9);
    assert!(rel(wang_k(1.0, 298.15), 0.09182580262129252) < 1e-9);
    // hotter cells fade faster at the same rate in the model's activation range
    assert!(wang_k(2.0, 318.15) > wang_k(2.0, 298.15));
    assert!((wang_b(2.0) - 21681.0).abs() < 1e-9);
    assert!((wang_b(1.25) - 26655.5).abs() < 1e-9);
}

#[test]
fn calendar_law_and_repeats_to_end_of_life() {
    assert!(rel(calendar_alpha(4.0, 298.15), 0.04428061383265549) < 1e-9);
    assert!(rel(calendar_alpha(4.0, 298.15) * 365f64.powf(0.75), 3.697713687925101) < 1e-9);
    assert!(calendar_alpha(3.6, 298.15) < calendar_alpha(4.0, 298.15));
    let r = repeats_to_eol(1.0, 0.0, 20.0, 0.55, 0.75).unwrap();
    assert!(rel(r, 232.0113) < 1e-5, "{r}");
    // mixed cycle and calendar loss: the solution satisfies the equation
    let r = repeats_to_eol(0.5, 0.2, 20.0, 0.55, 0.75).unwrap();
    assert!((0.5 * r.powf(0.55) + 0.2 * r.powf(0.75) - 20.0).abs() < 1e-9);
    assert!(repeats_to_eol(0.0, 0.0, 20.0, 0.55, 0.75).is_none());
}

#[test]
fn stepping_reproduces_the_closed_form() {
    // 2C current on a 10 Ah cell (20 A) for 100 h: 2000 Ah of throughput; calendar fade off
    let mut p = FadeParams::new(10.0);
    p.calendar = false;
    let mut s = FadeState::default();
    for _ in 0..360 {
        s.step(&p, 20.0, 298.15, 4.0, 1000.0);
    }
    assert!(rel(s.ah_total, 2000.0) < 1e-12);
    assert!(rel(s.q_cyc, 5.339391776785101) < 1e-9, "{}", s.q_cyc);
    assert!(s.q_cal == 0.0);
    // calendar only: 365 d at 4.0 V and 25 C
    let mut p = FadeParams::new(10.0);
    p.calendar = true;
    let mut s = FadeState::default();
    for _ in 0..365 {
        s.step(&p, 0.0, 298.15, 4.0, 86400.0);
    }
    assert!(rel(s.q_cal, 3.697713687925101) < 1e-9, "{}", s.q_cal);
    assert!(s.q_cyc == 0.0 && (s.loss() - s.q_cal).abs() < 1e-15);
    // cycle and calendar losses add
    let mut p = FadeParams::new(10.0);
    p.calendar = true;
    let mut s = FadeState::default();
    for _ in 0..100 {
        s.step(&p, 20.0, 298.15, 4.0, 3600.0);
    }
    assert!(rel(s.loss(), s.q_cyc + s.q_cal) < 1e-15 && s.q_cyc > 0.0 && s.q_cal > 0.0);
}
