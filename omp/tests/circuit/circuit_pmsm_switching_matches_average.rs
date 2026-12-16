//! PMSM / FOC drive with a switching inverter against the averaged inverter (example `drive_pmsm_switching_vs_average`):
//! the same speed ramp 0 → 1000 rpm over 0.1 s on a 0.02 kg·m² flywheel, 540 V DC link, 10 kHz SVPWM, 1 µs dead time.
//! (1) Both flywheels reach 1000 rpm = 104.72 rad/s (within 1 %; the speed loop has no steady error).
//! (2) The mean electromagnetic torque over the ramp is J·dω/dt = 0.02·104.72/0.1 = 20.94 N·m (within 5 %: the speed
//! loop lags the ramp and the window starts 20 ms after the ramp does), and switching and averaged drives agree (2 %).
//! (3) DC-link energy of the averaged drive: E_dc = ½Jω² + ∫P_cu dt (1 %, the magnetic energy is nearly zero at
//! i_d ≈ 0). (4) For the switching drive, E_dc = ½Jω² + ∫P_cu dt + ∫P_inv dt (5 %, the inverter loss is the
//! windowed average of the device model), and the switching drive takes more energy than the averaged one because the
//! inverter dissipates (but less than 5 % more).

use crate::common::*;

fn trapz(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

#[test]
fn switching_drive_matches_the_averaged_drive() {
    let p = demo_id("drive_pmsm_switching_vs_average");
    let r = run(&p, 0);
    let (j, w_end) = (0.02, 1000.0 * 2.0 * std::f64::consts::PI / 60.0);
    let wa = last(&r, "FlyAvg", "speed");
    let ws = last(&r, "FlySw", "speed");
    assert_rel_close(wa, w_end, 0.01, "averaged drive final speed");
    assert_rel_close(ws, w_end, 0.01, "switching drive final speed");
    // mean torque on the ramp
    let mean = |comp: &str| -> f64 {
        let te = channel(&r, comp, "electromagnetic torque");
        let v: Vec<f64> = r.time.iter().zip(&te).filter(|(t, _)| **t > 0.03 && **t < 0.10).map(|(_, x)| *x).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (ta, ts) = (mean("MotorAvg"), mean("MotorSw"));
    let t_ramp = j * w_end / 0.1;
    assert_rel_close(ta, t_ramp, 0.05, "averaged drive ramp torque J·α");
    assert_rel_close(ts, t_ramp, 0.05, "switching drive ramp torque J·α");
    assert_rel_close(ts, ta, 0.02, "switching against averaged ramp torque");
    // energy of the DC link
    let ke = |w: f64| 0.5 * j * w * w;
    let cu_a = trapz(&r.time, &channel(&r, "MotorAvg", "copper loss"));
    let cu_s = trapz(&r.time, &channel(&r, "MotorSw", "copper loss"));
    let inv = trapz(&r.time, &channel(&r, "InvSw", "total total loss (average)"));
    let ea = last(&r, "VdcAvg", "energy delivered");
    let es = last(&r, "VdcSw", "energy delivered");
    assert_rel_close(ke(wa) + cu_a, ea, 0.01, "averaged drive: ½Jω² + copper loss against the DC-link energy");
    assert_rel_close(
        ke(ws) + cu_s + inv,
        es,
        0.05,
        "switching drive: ½Jω² + copper + inverter loss against the DC-link energy",
    );
    assert!(es > ea && es < 1.05 * ea, "switching drive takes {es} J against {ea} J for the averaged drive");
}
