//! PCM thermal battery example (10 kg paraffin, ~42 °C melt, 25 W/K to a heat-transfer fluid at 60 °C, then 10 °C).
//!
//! * After the charge the latent energy stored is m·L = 10 kg·165 kJ/kg = 1.65 MJ; after the discharge it is 0.
//! * The stored energy relative to the start (20 °C, solid) at 9000 s is m·c_p·(T − T_0) + m·L (c_l = c_s = 2000), from
//!   the node temperature of that time.
//! * While the material melts (liquid fraction 0.1 to 0.9) the temperature rests inside the melting range
//!   313.15-317.15 K, and that takes (0.8·m·L + sensible heat in the range ≈ 47 kJ)/(G·(T_fluid − T_m)) =
//!   (1.32 MJ + 0.05 MJ)/450 W ≈ 3040 s (the heat flow varies by ±1 % over φ = 0.1…0.9, the mean temperature of that
//!   part of the range being T_m).
//! Tolerances: 0.5 % on the energies (the liquid fraction is a state of the backward Euler enthalpy balance),
//! 5 % on the duration (60 s output interval is 2 %).

use crate::common::*;

#[test]
fn battery_stores_m_l_on_a_plateau_inside_the_melting_range() {
    let r = run(&demo_id("th_pcm_thermal_battery"), 0);
    let t = &r.time;
    let at = |t0: f64| t.iter().position(|x| *x >= t0 - 1e-6).unwrap();
    let (m, l, cp, g, tm) = (10.0, 165_000.0, 2000.0, 25.0, 315.15);
    let lat = channel(&r, "Battery", "latent energy stored");
    let stored = channel(&r, "Battery", "stored energy");
    let temp = channel(&r, "Battery", "temperature");
    let phi = channel(&r, "Battery", "liquid fraction");
    let i = at(9000.0);
    assert!(
        rel(lat[i], m * l) < 5e-3,
        "latent energy after the charge {} MJ vs m·L = {} MJ",
        lat[i] / 1e6,
        m * l / 1e6
    );
    let e_ref = m * cp * (temp[i] - 293.15) + m * l;
    assert!(
        rel(stored[i], e_ref) < 5e-3,
        "stored energy {} MJ vs m·c_p·ΔT + m·L = {} MJ",
        stored[i] / 1e6,
        e_ref / 1e6
    );
    assert!(lat.last().unwrap().abs() < 5e-3 * m * l, "latent energy after the discharge {} J", lat.last().unwrap());
    // plateau: inside the melting range while partly molten, 0.1 < φ < 0.9 for about 3040 s of the charge
    let mut dur = 0.0;
    for k in 1..=i {
        if phi[k] > 0.1 && phi[k] < 0.9 {
            assert!(
                temp[k] > tm - 2.0 - 1e-6 && temp[k] < tm + 2.0 + 1e-6,
                "t = {} s: T = {} K outside the melting range with φ = {}",
                t[k],
                temp[k],
                phi[k]
            );
            dur += t[k] - t[k - 1];
        }
    }
    let dur_ref = (0.8 * m * l + m * cp * 2.36) / (g * (333.15 - tm));
    assert!((dur - dur_ref).abs() < 0.05 * dur_ref, "plateau duration {dur} s vs {dur_ref} s");
}
