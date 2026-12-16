//! PID Controller driving the frequency reference `f_ref` of a V/Hz Controller (`ctl_pid` -> `el_vhz`): the PID reads the rotor speed
//! of an induction motor (2 pole pairs, R_s = 3.7 ohm, R_R = 2.1 ohm, L_sigma = 21 mH, L_M = 224 mH, fan load T = 4.4e-4 w^2) and
//! its output is the stator frequency. With integral action the speed reaches the set-point r = 120 rad/s, so the machine torque
//! equals the load torque 4.4e-4 r^2 = 6.336 N m, and the frequency settles at the root f* of the steady-state equivalent-circuit
//! torque of the inverse-Gamma circuit (peak-value phasors, as in the induction torque-slip test),
//!   Z = R_s + j w_s L_sigma + (j w_s L_M || R_R/s),  I_R = I_s j w_s L_M/(j w_s L_M + R_R/s),  T = 1.5 p |I_R|^2 R_R/(s w_s),
//! with the V/Hz voltage law v_pk = v_boost + (v_rated sqrt(2/3) - v_boost) |f|/f_rated at the slip s = 1 - p w/w_s. The root is found
//! here by bisection (about 39.0 Hz, 0.8 Hz above the synchronous frequency p r/(2 pi) = 38.2 Hz). The loop runs on the averaged
//! inverter, whose dq model matches the phasor torque to about 1 % (the induction torque test tolerance), and the final values are
//! averaged over the last 0.5 s: the speed is held to 0.5 % of r (integral action), the frequency to 0.15 Hz (the torque is
//! steep in f, 1 % of torque is 0.03 Hz plus the circuit uncertainty), the voltage to 0.5 % of the law at the recorded frequency.

use crate::common::*;
use num_complex::Complex64;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

fn mean_tail(t: &[f64], y: &[f64], from: f64) -> f64 {
    let v: Vec<f64> = t.iter().zip(y).filter(|(ti, _)| **ti >= from).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn speed_pid_sets_the_stator_frequency_to_the_equivalent_circuit_root() {
    let p = demo_id("ctl_pid_vhz_frequency_reference");
    let (pp, rs, rr, ls, lm) = (2.0, 3.7, 2.1, 0.021, 0.224);
    let (v_rated, f_rated, v_boost) = (400.0, 50.0, num_of(&p, "VHz", "v_boost"));
    let k_load = num_of(&p, "Motor", "load_quad");
    let w_set = match p.components.iter().find(|c| c.name == "SpeedPID").unwrap().params.get("sp") {
        Some(Value::Func(FnSpec::Const { v })) => *v,
        other => panic!("sp = {other:?}"),
    };
    let t_load = k_load * w_set * w_set;
    let vn = v_rated * (2.0_f64 / 3.0).sqrt();
    let vpk = |f: f64| v_boost + (vn - v_boost) * f.abs() / f_rated;
    let torque = |f: f64| {
        let ws = 2.0 * std::f64::consts::PI * f;
        let s = 1.0 - pp * w_set / ws;
        let j = Complex64::i();
        let rrs = Complex64::new(rr / s, 0.0);
        let zm = j * ws * lm;
        let z = rs + j * ws * ls + zm * rrs / (zm + rrs);
        let i_s = Complex64::new(vpk(f), 0.0) / z;
        let ir = i_s * zm / (zm + rrs);
        1.5 * pp * ir.norm_sqr() * rr / (s * ws)
    };
    let (mut lo, mut hi) = (pp * w_set / (2.0 * std::f64::consts::PI) + 1e-6, 60.0);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if torque(mid) < t_load { lo = mid } else { hi = mid }
    }
    let f_star = lo;
    let f_sync = pp * w_set / (2.0 * std::f64::consts::PI);
    assert!(f_star > f_sync && f_star - f_sync < 2.0, "equivalent-circuit root {f_star} Hz (synchronous {f_sync} Hz)");

    let r = run(&p, 0);
    let t = r.time.clone();
    assert!(t[t.len() - 1] >= 3.9);
    let tail = t[t.len() - 1] - 0.5;
    let w = mean_tail(&t, &channel(&r, "Motor", "speed"), tail);
    assert_rel_close(w, w_set, 0.005, "settled speed (integral action)");
    let f = mean_tail(&t, &channel(&r, "VHz", "stator frequency"), tail);
    close(f, f_star, 0.15, "settled stator frequency vs equivalent-circuit root");
    let f_pid = mean_tail(&t, &channel(&r, "SpeedPID", "output"), tail);
    close(f_pid, f, 0.05, "PID output is the frequency reference");
    let v = mean_tail(&t, &channel(&r, "VHz", "voltage amplitude"), tail);
    assert_rel_close(v, vpk(f), 0.005, "voltage amplitude from the V/Hz law at the settled frequency");
    let te = mean_tail(&t, &channel(&r, "Motor", "electromagnetic torque"), tail);
    assert_rel_close(te, t_load, 0.02, "machine torque equals the fan torque");
    // the frequency rose from zero under the ramp limit and stayed below the rated frequency
    let fs = channel(&r, "VHz", "stator frequency");
    assert!(fs.iter().all(|&x| x <= f_rated + 1e-6), "frequency above the 50 Hz limit");
    assert!(fs[0].abs() < 1e-6, "starts at zero frequency");
}
