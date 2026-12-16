//! The `bouncing_balls` example (SMC Hertz contact): three spheres (r = 0.1 m, ρ = 1000 kg/m³) with
//! restitution e = 0.8 (Rubber), 0.2 (Clay) and 0.6 (Spinning, with spin and a sideways speed) are released from
//! a centre height of z₀ = 1 m on a floor of restitution 1, so each rebounds with its own coefficient.
//!
//! Reference: for an instantaneous impact from fall height h₀ = z₀ − r = 0.9 m, the analytical first
//! rebound height above contact is h_reb = e²·h₀ and the centre apex is z_inst = r + e²·h₀
//! (0.676 / 0.136 / 0.424 m). Because the SMC Hertz contact is soft (duration t_c ≈ 12 ms at
//! E = 20 MPa), gravity acts during the contact and lowers each rebound peak slightly below z_inst
//! (by ~3 / 7 / 6 mm). We assert directly against the analytical z_inst = r + e²·h₀: no energy gain
//! above z_inst, finite-contact shift within 10 mm below z_inst, rebound height h_reb = apex − r
//! within 3 % of e²·h₀ for e ≥ 0.6 (Rubber and Spinning), and monotonic ordering Rubber > Spinning > Clay.

use crate::common::*;

/// Centre height at the first rebound peak: the first local maximum after the first local minimum (the impact).
fn first_rebound_apex(z: &[f64]) -> f64 {
    let i0 = (1..z.len() - 1).find(|&i| z[i] < z[i - 1] && z[i] <= z[i + 1]).expect("impact");
    let j = (i0 + 1..z.len() - 1)
        .find(|&i| z[i] > z[i0] + 0.02 && z[i] > z[i - 1] && z[i] >= z[i + 1])
        .expect("rebound apex");
    z[j]
}

#[test]
fn bouncing_balls_rebound_peaks() {
    let mut p = demo_id("bouncing_balls");
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let (radius, z0) = (0.1f64, 1.0f64);
    let h0 = z0 - radius;
    let mut fails = vec![];
    let mut apices = [0.0f64; 3];
    for (idx, (name, e)) in [("Rubber", 0.8f64), ("Clay", 0.2f64), ("Spinning", 0.6f64)].into_iter().enumerate() {
        let apex = first_rebound_apex(&channel(&r, name, "position z"));
        apices[idx] = apex;
        let h_exact = e * e * h0;
        let z_inst = radius + h_exact;
        // Finite-duration gravity lowers the peak below the instantaneous analytical height z_inst.
        if apex > z_inst + 0.002 || z_inst - apex > 0.010 {
            fails.push(format!(
                "{name} (e={e}): rebound apex {apex:.4} m vs analytical r + e²·h₀ = {z_inst:.4} m (shift {:+.4} m)",
                apex - z_inst
            ));
        }
        // For moderate/high restitution, rebound height above the floor matches e²·h₀ within 3 %.
        if e >= 0.6 && rel(apex - radius, h_exact) > 0.03 {
            fails.push(format!(
                "{name} (e={e}): rebound height {:.4} m vs e²·h₀ = {h_exact:.4} m ({:.2} % off)",
                apex - radius,
                100.0 * rel(apex - radius, h_exact)
            ));
        }
    }
    assert!(
        apices[0] > apices[2] && apices[2] > apices[1] && apices[1] > radius,
        "rebound ordering failed: Rubber={}, Spinning={}, Clay={}",
        apices[0],
        apices[2],
        apices[1]
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
