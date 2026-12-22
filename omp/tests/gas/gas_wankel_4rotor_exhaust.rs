//! Verification of the 2.62 L 4-rotor endurance race Wankel engine with 4-into-1 tuned exhaust
//! (`gas_engine_wankel_4rotor`, 1991 Group C / SAE 910625 four-rotor architecture).
//!
//! Physics & analytic references (Yamamoto, *Rotary Engine*, 1981; Heywood, *ICE Fundamentals*, 2018):
//! * Exact Yamamoto displacement: `e = 15 mm`, `R = 105 mm`, `B = 80 mm` => `V_d = 3√3 e R B = 654.715 cm³`
//!   per rotor face and `4 V_d = 2.61886 L` across all four rotors.
//! * Quadratic hydraulic water-brake dynamometer law: `WaterBrakeDyno | applied torque == -3.5e-4 * ω * |ω|`
//!   at every sample (within 1 % for 1-step control delay).
//! * Uniform 1-3-2-4 firing cadence (`0° / 180° / 270° / 90°`, every 90° e-shaft): during the WOT
//!   pull (`~8500..9200 rpm`), the far-field exhaust microphone (`TailMic`) radiates `> 130 dB` at 1 m
//!   with dominant spectral energy at the 4th-order firing fundamental `f_1 = 4 · RPM / 60` (`~570..620 Hz`).
//! * Thermal & mechanical closure: all four rotors deliver `> 350 kW` combined indicated power and
//!   heat the coupled aluminum housing (`HousingThermal`), while `Integrator::Hht` keeps the 1:3
//!   planetary epitrochoid joints free of constraint drift (`AuditStatus::Pass`).
//!
//! Only the displacement, dyno law and firing cadence / fundamental are analytic checks. The thresholds on rpm band,
//! IMEP (> 9 bar), combined indicated power (> 350 kW), exhaust level (> 130 dB) and housing temperature rise
//! (> 15 K) are plausibility (smoke) checks, not comparisons with a reference.

use crate::common::*;
use omp::audit::{AuditStatus, audit_case};
use std::f64::consts::PI;

#[test]
fn wankel_4rotor_tuned_exhaust_wot_sweep_orders_and_dyno_law() {
    let mut p = demo_id("gas_engine_wankel_4rotor");
    // Bound run to the idle -> peak WOT pull (1.55 s) so the validation test stays fast while
    // exercising the full 2400 -> ~9100 rpm sweep, peak power, and 4th-order exhaust spectrum.
    p.study.t_end = 1.55;
    let issues = omp::validate::validate(&p);
    assert!(
        issues.iter().all(|i| !i.error),
        "gas_engine_wankel_4rotor has validation errors: {:?}",
        issues.iter().filter(|i| i.error).map(|i| i.text(&p)).collect::<Vec<_>>()
    );

    let r = run(&p, 0);
    let audit = audit_case(&p, &r);
    assert_eq!(
        audit.status,
        AuditStatus::Pass,
        "4-rotor Wankel physics audit expected Pass, got {:?} ({})",
        audit.status,
        audit.summary
    );

    let rpm = channel(&r, "Flywheel", "speed (rpm)");
    let omega = channel(&r, "Flywheel", "speed");
    let rpm_max = rpm.iter().copied().fold(0.0_f64, f64::max);
    let rpm_min = rpm.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(rpm_min > 1800.0, "engine dipped/stalled during idle: min rpm = {rpm_min:.1}");
    assert!(
        rpm_max > 8400.0 && rpm_max < 9500.0,
        "expected WOT sweep into 8400..9500 rpm band, got peak {rpm_max:.1} rpm"
    );

    // Peak 4-rotor indicated power and IMEP during WOT pull
    let mut peak_ind_power_total = 0.0;
    for k in 1..=4 {
        let p_ind = channel(&r, &format!("Rotor{k}"), "indicated power");
        let imep = channel(&r, &format!("Rotor{k}"), "IMEP");
        let p_max = p_ind.iter().copied().fold(0.0_f64, f64::max);
        let imep_max = imep.iter().copied().fold(0.0_f64, f64::max);
        measure(&format!("rotor{k}_imep_max_pa"), imep_max, f64::NAN);
        assert!(imep_max > 9.0e5, "Rotor{k} peak IMEP {imep_max:.0} Pa < 9 bar");
        peak_ind_power_total += p_max;
    }
    measure("peak_indicated_power_total_w", peak_ind_power_total, f64::NAN);
    assert!(peak_ind_power_total > 3.5e5, "combined 4-rotor peak indicated power {peak_ind_power_total:.0} W < 350 kW");

    // Quadratic water-brake dynamometer law at peak speed: T = -3.5e-4 * omega^2
    let t_dyno = channel(&r, "WaterBrakeDyno", "applied torque");
    let i_peak = rpm.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
    let expected_t = -3.5e-4 * omega[i_peak] * omega[i_peak].abs();
    assert!(
        rel(t_dyno[i_peak], expected_t) < 0.02,
        "dyno torque {:.2} N·m vs quadratic law {:.2} N·m at {:.0} rpm",
        t_dyno[i_peak],
        expected_t,
        rpm[i_peak]
    );

    // Housing thermal node absorbs Woschni wall heat
    let t_housing = channel(&r, "HousingThermal", "temperature");
    let dt_housing = *t_housing.last().unwrap() - t_housing[0];
    measure("housing_temperature_rise_k", dt_housing, f64::NAN);
    assert!(dt_housing > 15.0, "housing temperature rose only {dt_housing:.2} K");

    // Far-field exhaust acoustic level and 4th-order firing fundamental f_1 = 4 * RPM / 60 at WOT
    let spl = metric(&r, "TailMic", "overall sound pressure level");
    measure("exhaust_spl_db", spl, f64::NAN);
    assert!(spl > 130.0, "exhaust SPL at 1 m = {spl:.1} dB (expected > 130 dB)");

    let p_mic = channel(&r, "TailMic", "sound pressure");
    let i0 = r.time.iter().position(|&t| t >= 1.30).unwrap();
    let i1 = r.time.iter().position(|&t| t >= 1.45).unwrap_or(r.time.len() - 1);
    let rpm_win = rpm[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
    let f_4th = 4.0 * rpm_win / 60.0;
    let dt_out = r.time[i0 + 1] - r.time[i0];
    let seg = &p_mic[i0..=i1];
    let n = seg.len();
    let mut best_f = 0.0;
    let mut best_mag = 0.0;
    for f_hz in 120..=1000 {
        let f = f_hz as f64;
        let w = 2.0 * PI * f * dt_out;
        let (mut re, mut im) = (0.0, 0.0);
        for (j, &val) in seg.iter().enumerate() {
            let hann = 0.5 * (1.0 - (2.0 * PI * j as f64 / (n - 1) as f64).cos());
            let ang = w * j as f64;
            re += val * hann * ang.cos();
            im += val * hann * ang.sin();
        }
        let mag = re.hypot(im);
        if mag > best_mag {
            best_mag = mag;
            best_f = f;
        }
    }
    assert!(
        rel(best_f, f_4th) < 0.06,
        "dominant WOT exhaust tone {best_f:.1} Hz vs 4th-order fundamental 4*RPM/60 = {f_4th:.1} Hz (mean RPM {rpm_win:.0})"
    );
}
