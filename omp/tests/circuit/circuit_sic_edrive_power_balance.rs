//! Default-run electro-mechanical power and energy balance of the 800 V SiC electric traction drive
//! (`opt_sic_edrive_inverter_motor_pareto`, nominal case).
//!
//! Physics:
//! - Over the steady-state window [0.03, 0.06] s, the 800 V DC battery bus supplies the inverter
//!   conduction loss, inverter switching loss (drawn from the DC link by `LossSum`), motor copper loss,
//!   and motor mechanical output power:
//!     P_bus = P_motor_el + P_cond + P_sw = P_mech + P_cu + P_cond + P_sw.
//! - Micro-step-integrated energy channels (`BatteryBus800V.energy delivered` and `IPM_Motor.electrical energy`)
//!   avoid Nyquist aliasing from the 16 kHz PWM carrier sampled at out_dt = 20 us.
//! - Over the full transient [0, 0.06] s, total energy delivered by the bus equals mechanical work +
//!   motor copper loss + inverter conduction loss + inverter switching loss + stored stator magnetic
//!   energy change ΔE_mag = 1.5 * (0.5 * L_d * i_d^2 + 0.5 * L_q * i_q^2).

use crate::common::*;

fn at_time(t: &[f64], y: &[f64], target: f64) -> f64 {
    let idx = t
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| ((*a - target).abs()).total_cmp(&((*b - target).abs())))
        .map(|(k, _)| k)
        .expect("non-empty time series");
    y[idx]
}

fn mean_win(t: &[f64], y: &[f64], t0: f64, t1: f64) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for (&ti, &yi) in t.iter().zip(y.iter()) {
        if ti >= t0 - 1e-12 && ti <= t1 + 1e-12 {
            sum += yi;
            n += 1;
        }
    }
    assert!(n > 0, "empty window [{t0}, {t1}]");
    sum / n as f64
}

fn trapz(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

#[test]
fn sic_edrive_inverter_motor_power_and_energy_balance() {
    let p = demo_id("opt_sic_edrive_inverter_motor_pareto");
    let r = run(&p, 0);
    let t = &r.time;

    let e_bus = channel(&r, "BatteryBus800V", "energy delivered");
    let e_mot = channel(&r, "IPM_Motor", "electrical energy");
    let p_mech_ch = channel(&r, "IPM_Motor", "mechanical power");
    let p_cu_ch = channel(&r, "IPM_Motor", "copper loss");
    let p_cond_avg = channel(&r, "SiC_Inverter", "total conduction loss (average)");
    let p_sw_avg = channel(&r, "SiC_Inverter", "total switching loss (average)");

    // Windowed steady-state [0.03, 0.06] s power balance (anti-aliased energy differences).
    let dt_win = 0.03;
    let p_bus = (at_time(t, &e_bus, 0.06) - at_time(t, &e_bus, 0.03)) / dt_win;
    let p_mot_el = (at_time(t, &e_mot, 0.06) - at_time(t, &e_mot, 0.03)) / dt_win;
    let p_mech = mean_win(t, &p_mech_ch, 0.03, 0.06);
    let p_cu = mean_win(t, &p_cu_ch, 0.03, 0.06);
    let p_cond = (0.06 * at_time(t, &p_cond_avg, 0.06) - 0.03 * at_time(t, &p_cond_avg, 0.03)) / dt_win;
    let p_sw = (0.06 * at_time(t, &p_sw_avg, 0.06) - 0.03 * at_time(t, &p_sw_avg, 0.03)) / dt_win;

    assert!(p_sw > 50.0, "switching loss must be non-trivial: {p_sw:.2} W");
    assert!(p_cond > 100.0, "conduction loss must be non-trivial: {p_cond:.2} W");

    // Motor electrical energy input matches mechanical power + copper loss (within 0.5 %).
    assert_rel_close(p_mot_el, p_mech + p_cu, 0.005, "motor electrical power = P_mech + P_cu");
    // Bus electrical power closes with motor electrical power + conduction + switching loss (within 0.5 %).
    assert_rel_close(
        p_bus,
        p_mot_el + p_cond + p_sw,
        0.005,
        "DC bus power = motor electrical power + conduction + switching loss",
    );
    assert!(
        p_bus >= p_mot_el + p_cond + 0.5 * p_sw,
        "DC bus ({p_bus:.1} W) must draw inverter conduction ({p_cond:.1} W) and switching ({p_sw:.1} W) above motor ({p_mot_el:.1} W)"
    );

    // Full-run [0, 0.06] s energy conservation including stored stator magnetic energy.
    let e_bus_tot = *e_bus.last().unwrap();
    let e_mech_tot = trapz(t, &p_mech_ch);
    let e_cu_tot = trapz(t, &p_cu_ch);
    let t_end = *t.last().unwrap();
    let e_cond_tot = t_end * *p_cond_avg.last().unwrap();
    let e_sw_tot = t_end * *p_sw_avg.last().unwrap();
    let id = channel(&r, "IPM_Motor", "id");
    let iq = channel(&r, "IPM_Motor", "iq");
    let e_mag = |k: usize| 1.5 * (0.5 * 0.65e-3 * id[k] * id[k] + 0.5 * 1.75e-3 * iq[k] * iq[k]);
    let de_mag = e_mag(t.len() - 1) - e_mag(0);
    assert_rel_close(
        e_bus_tot,
        e_mech_tot + e_cu_tot + e_cond_tot + e_sw_tot + de_mag,
        0.005,
        "total bus energy = mechanical + copper + inverter (cond + sw) + stored magnetic energy",
    );

    // Nominal net drive efficiency strictly in (85, 99) %.
    let p_pump = 30.0 * (300.0_f64 / 150.0).powf(2.5);
    let eff_pct = 100.0 * p_mech / (p_bus + p_pump);
    assert!((85.0..99.0).contains(&eff_pct), "nominal net drive efficiency {eff_pct:.3}% out of (85, 99)%");
}
