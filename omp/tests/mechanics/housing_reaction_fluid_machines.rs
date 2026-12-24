//! Housing reaction of fluid machines on a free frame (example `housing_fluid_machines`): an R-134a compressor, a
//! centrifugal pump and a fuel plunger driven through their shaft interfaces, a shaft reduced-order model, and a
//! double-acting hydraulic cylinder with rod and housing bodies, each housing interface on a free body (no gravity,
//! no joints). Rotary lanes: J_f·(ω_f − ω_f0) + J_b·ω_b = 0 about the housing axis at every sample, with the exchanged
//! momentum J_b·max|ω_b| clearly non-zero (an unwired housing reacts on the ground) and the frame turning against the
//! flywheel. Cylinder lane: m_r·v_r + m_h·v_h = 0, the net hydraulic force of the 1 bar pressure difference acting on
//! the 50 mm bore is F = ΔP·A = 1e5 Pa · π/4 · 0.05² = 196.35 N (within 2 %: the line losses), and m_r·v_r = ∫F dt (1 %).
//! Tolerance 1e-3 of the exchanged momentum: the 1e-6 kg·m² reaction shafts and the one-step lag of the shaft coupling.

use crate::common::*;

fn check_rotary(r: &CaseResult, fly: &str, frame: &str, jf: f64, jb: f64, w0: f64, min_exchange: f64) {
    let wf = channel(r, fly, "speed");
    let wb = channel(r, frame, "angular velocity z");
    let exchanged = wb.iter().fold(0.0f64, |a, x| a.max((jb * x).abs()));
    assert!(
        exchanged > min_exchange,
        "{frame}: only {exchanged} kg·m²/s exchanged with the housing (< {min_exchange})"
    );
    for (k, (a, c)) in wf.iter().zip(&wb).enumerate() {
        let l = jf * (a - w0) + jb * c;
        assert_abs_below(
            l,
            0.0,
            1e-3 * exchanged,
            &format!("{fly}/{frame} sample {k}: momentum (flywheel {a} rad/s, frame {c} rad/s, exchanged {exchanged})"),
        );
    }
    let (a, c) = (*wf.last().unwrap(), *wb.last().unwrap());
    assert!(a < w0 && c > 0.0, "{fly}/{frame}: flywheel {a} rad/s (start {w0}), frame {c} rad/s");
}

#[test]
fn housing_reaction_fluid_machines_conserve_momentum() {
    let p = demo_id("housing_fluid_machines");
    let r = run(&p, 0);
    check_rotary(&r, "FlyRef", "FrameRef", 0.01, 0.02, 366.5, 0.01);
    check_rotary(&r, "FlyPump", "FramePump", 0.005, 0.02, 314.16, 0.01);
    check_rotary(&r, "FlyPlunger", "FramePlunger", 0.05, 0.1, 62.83, 0.02);
    check_rotary(&r, "FlyRom", "FrameRom", 0.02, 0.04, 100.0, 0.2);
    // hydraulic cylinder: rod (5 kg) against the housing body (20 kg)
    let vr = channel(&r, "RodBody", "velocity x");
    let vh = channel(&r, "BlockBody", "velocity x");
    let pmax = vr.iter().fold(0.0f64, |a, x| a.max((5.0 * x).abs()));
    assert!(pmax > 5.0, "the cylinder exchanges no momentum with its housing: {pmax} kg·m/s");
    for (k, (a, c)) in vr.iter().zip(&vh).enumerate() {
        let l = 5.0 * a + 20.0 * c;
        assert_abs_below(l, 0.0, 1e-3 * pmax, &format!("cylinder sample {k}: momentum (rod {a} m/s, housing {c} m/s)"));
    }
    assert!(vr.last().unwrap() > &0.0 && vh.last().unwrap() < &0.0, "rod and housing must move apart");
    let force = channel(&r, "Cylinder", "hydraulic force");
    let area = std::f64::consts::PI / 4.0 * 0.05 * 0.05;
    assert_rel_close(*force.last().unwrap(), 1e5 * area, 0.02, "hydraulic force");
    let impulse: f64 = (1..r.time.len()).map(|k| 0.5 * (force[k] + force[k - 1]) * (r.time[k] - r.time[k - 1])).sum();
    assert_rel_close(5.0 * vr.last().unwrap(), impulse, 0.01, "rod momentum against the force impulse");
}
