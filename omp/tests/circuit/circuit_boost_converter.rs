//! Boost converter in continuous conduction (12 V -> 24 V ideal, D = 0.5, f_sw = 100 kHz,
//! L = 100 µH with R_L = 5 mΩ, C = 100 µF, R_load = 10 Ω, MOSFET R_on = 15 mΩ, Schottky
//! V_f = 0.35 V, R_d = 12 mΩ):
//!   - Conduction-loss-adjusted steady output:
//!     V_out = (V_in - (1 - D) V_f) / ((1 - D) + R_eff / ((1 - D) R_load)) ≈ 23.48 V
//!     where R_eff = R_L + D R_on + (1 - D) R_d.
//!   - Settling: state-space averaged LC envelope has ω_0 = (1 - D)/√(LC) = 5000 rad/s
//!     (T_0 = 1.257 ms) and damping time constant τ = 2 / (1/(R_load C) + R_eff/L) ≈ 1.69 ms;
//!     running to 6.0 ms (~3.55 τ) and averaging over [5.0 ms, 6.0 ms] eliminates C dV/dt bias.
//!   - Charge balance: mean inductor current I_L = V_out / ((1 - D) R_load) (< 2%).
//!   - Switching ripples with 0.5 µs sampling (20 samples per 10 µs period, hitting exact
//!     switching transitions at 0, 5, 10 µs): ΔV_out = I_out D / (C f_sw) and
//!     ΔI_L = (V_in - I_L (R_L + R_on)) D / (L f_sw) (< 10%).

use crate::common::*;

fn mean_after(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let d = channel(r, comp, name);
    let v: Vec<f64> = r.time.iter().zip(&d).filter(|(t, _)| **t >= t0 - 1e-12).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

fn peak_to_peak_after(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let d = channel(r, comp, name);
    let tail: Vec<f64> = r.time.iter().zip(&d).filter(|(t, _)| **t >= t0 - 1e-12).map(|(_, y)| *y).collect();
    tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - tail.iter().cloned().fold(f64::INFINITY, f64::min)
}

#[test]
fn boost_converter() {
    let mut p = demo_id("el_boost");
    // Sample at 0.5 µs (20 pts / 10 µs period, landing on switching edges at 0 and 5 µs)
    // and run to 6.0 ms (~3.55 τ of the 1.69 ms LC envelope) so steady-state charge balance closes.
    p.study.t_end = 6.0e-3;
    p.study.dt = 0.5e-6;
    p.study.out_dt = 0.5e-6;
    let r = run(&p, 0);

    let (vin, duty, fsw, l, c, r_load) = (12.0, 0.5, 100e3, 100e-6, 100e-6, 10.0);
    let (r_l, r_on, v_f, r_d) = (5e-3, 0.015, 0.35, 0.012);
    let r_eff = r_l + duty * r_on + (1.0 - duty) * r_d;
    let vout_ref = (vin - (1.0 - duty) * v_f) / ((1.0 - duty) + r_eff / ((1.0 - duty) * r_load));

    let t_avg = 5.0e-3;
    let vout = mean_after(&r, "C1", "voltage", t_avg);
    assert!(
        rel(vout, vout_ref) < 0.02,
        "Vout {vout:.4} V vs conduction-loss-adjusted {vout_ref:.4} V"
    );
    let il = mean_after(&r, "L1", "current", t_avg);
    let il_ref = vout / ((1.0 - duty) * r_load);
    assert!(
        rel(il, il_ref) < 0.02,
        "I_L {il:.4} A vs Vout/((1-D)R)={il_ref:.4} A"
    );

    let t_rip = p.study.t_end - 1.0 / fsw;
    let ripple_v = peak_to_peak_after(&r, "C1", "voltage", t_rip);
    let dv_ref = (vout / r_load) * duty / (c * fsw);
    assert!(
        rel(ripple_v, dv_ref) < 0.10,
        "Vout ripple {ripple_v:.5} V vs Iout*D/(C*f_sw)={dv_ref:.5} V"
    );

    let ripple_i = peak_to_peak_after(&r, "L1", "current", t_rip);
    let di_ref = (vin - il * (r_l + r_on)) * duty / (l * fsw);
    assert!(
        rel(ripple_i, di_ref) < 0.10,
        "I_L ripple {ripple_i:.5} A vs (Vin - I_L(R_L+R_on))D/(L*f_sw)={di_ref:.5} A"
    );
}
