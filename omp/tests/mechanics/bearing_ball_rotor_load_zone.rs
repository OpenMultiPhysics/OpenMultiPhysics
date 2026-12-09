//! Rolling bearing force element (`bearing_rolling`) on the `bearing_ball_rotor` example: a 200 kg rotor in two
//! 6209-type deep groove ball bearings (Z = 9, D = 12.7 mm, d_m = 65 mm, f_i / f_o = 0.52 / 0.53, steel, zero
//! clearance) at 1500 rpm, F_r = m g / 2 = 981 N per bearing.
//!
//! Expected (Hertz contacts summed over the balls, K = 1.098e10 N/m^1.5 from the Hamrock–Brewe contact ellipses):
//! * radial load of each bearing 981 N on average (statics; 1 %);
//! * the largest ball load swings between 478.0 N (a ball on the load line, Q_max = F_r / Σ cos^2.5 ψ_j, Z Q_max / F_r =
//!   4.385 against the Stribeck–Sjövall 4.37) and 432.6 N (two balls ±20° off it) as the cage turns (2 %: the
//!   varying-compliance vibration at 90.5 Hz, below the 174 Hz bounce mode, changes the shaft position by < 1 %);
//! * mean radial displacement (F_r / (K Σ cos^2.5 ψ))^(2/3) = 12.32 ... 12.37 µm (2 %);
//! * the displacement pulses at the outer-race ball-pass frequency Z (1 - D/d_m) f_s / 2 = 90.5 Hz (3 %);
//! * Basic rating life of the monitor (C = 30 kN): L10h = (30 kN / 981 N)^3 · 10^6 / (60 · 1500) = 317 770 h (3 %, the load
//!   ripple enters with the third power).

use crate::common::*;

#[test]
fn bearing_ball_rotor_load_zone() {
    let r = run(&demo_id("bearing_ball_rotor"), 0);
    let t = r.time.clone();
    let sel: Vec<usize> = (0..t.len()).filter(|&k| t[k] > 0.12).collect();
    assert!(sel.len() > 100, "{} samples after the start-up", sel.len());
    let pick = |name: &str| -> Vec<f64> {
        let v = channel(&r, "BearingA", name);
        sel.iter().map(|&k| v[k]).collect()
    };
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let fr = pick("radial force Fr");
    assert!(rel(mean(&fr), 981.0) < 0.01, "mean radial load {} N", mean(&fr));
    let q = pick("max element load Qmax");
    let (qmax, qmin) = (q.iter().cloned().fold(f64::MIN, f64::max), q.iter().cloned().fold(f64::MAX, f64::min));
    assert!(rel(qmax, 478.0) < 0.02, "Qmax peak {qmax} N vs 478.0");
    assert!(rel(qmin, 432.6) < 0.02, "Qmax trough {qmin} N vs 432.6");
    let x = pick("radial displacement");
    assert!(rel(mean(&x), 12.35e-6) < 0.02, "mean radial displacement {} m", mean(&x));
    let ts: Vec<f64> = sel.iter().map(|&k| t[k]).collect();
    let fp = 1.0 / period(&ts, &x, 0.12);
    assert!(rel(fp, 90.52) < 0.03, "displacement ripple at {fp} Hz vs the ball-pass frequency 90.5 Hz");
    assert!(pick("loaded elements").iter().all(|n| *n >= 3.0 && *n <= 5.0));
    assert!(rel(mean(&pick("speed (rpm)")), 1500.0) < 1e-3);
    let l10h = r.metrics.iter().find(|m| m.0 == "LifeA" && m.1 == "L10h").map(|m| m.2).expect("L10h metric of LifeA");
    assert!(rel(l10h, 317_770.0) < 0.03, "L10h = {l10h} h");
}
