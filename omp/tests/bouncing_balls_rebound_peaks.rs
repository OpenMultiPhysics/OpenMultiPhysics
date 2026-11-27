//! The `bouncing_balls` example (SMC Hertz contact): three spheres (r = 0.1 m, ρ = 1000 kg/m³) with
//! restitution e = 0.8 (Rubber), 0.2 (Clay) and 0.6 (Spinning, with spin and a sideways speed) are released from
//! a centre height of 1 m on a floor of restitution 1, so each rebounds with its own coefficient.
//!
//! Reference: an instantaneous impact gives the rebound peak of the centre r + e²·h0 with h0 = 0.9 m the fall
//! height of the centre: 0.676 / 0.136 / 0.424 m. The contact is soft (about 12 ms), so the weight acts during
//! the impact and lowers the peak (most for the clay, whose rebound speed is smallest): the peaks of the
//! example are 0.673 / 0.129 / 0.418 m (from the equation of motion of the damped contact). The tolerance is ±5 mm: 0.7 % of the Rubber peak, and below the difference between the
//! instantaneous and the soft impact for the Clay.

mod common;
use common::*;

/// Centre height at the first rebound peak: the first local maximum after the first local minimum (the impact).
fn first_rebound_apex(z: &[f64]) -> f64 {
    let i0 = (1..z.len() - 1).find(|&i| z[i] < z[i - 1] && z[i] <= z[i + 1]).expect("impact");
    let j = (i0 + 1..z.len() - 1).find(|&i| z[i] > z[i0] + 0.02 && z[i] > z[i - 1] && z[i] >= z[i + 1]).expect("rebound apex");
    z[j]
}

#[test]
fn bouncing_balls_rebound_peaks() {
    let mut p = demo_id("bouncing_balls");
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let mut fails = vec![];
    for (name, expected) in [("Rubber", 0.673), ("Clay", 0.129), ("Spinning", 0.418)] {
        let apex = first_rebound_apex(&channel(&r, name, "position z"));
        if (apex - expected).abs() > 0.005 {
            fails.push(format!("{name}: first rebound peak {apex:.4} m vs {expected} m"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
