//! IMU feedback loop (Chrono::Sensor): a rotor (inertia I about z, initial spin w0) sits on a Rotary Motor in torque control. The IMU's
//! z gyroscope output goes through a Signal Gain K (negative) and a Signal Actuator to the motor torque, tau = K w_z, so the loop is
//! a viscous damper built from the sensor signal: I w' = K w_z gives
//!   w(t) = w0 exp(-t/tau_c),  tau_c = I/|K| = 0.5 s,  integral of tau dt = -I (w0 - w(T)) (angular impulse).
//! The gyroscope holds each sample for 5 ms (200 Hz) and the loop adds a 1 ms hold, a delay of about 3.5 ms in a loop of rate
//! |K|/I = 2 1/s, i.e. a 0.7 % change of the decay rate: the worst deviation from the exponential stays within 2 % of w0 (the
//! recorded samples are compared at their time stamps), the angular impulse within 3 %. The other five IMU outputs end in monitor
//! gains: no gravity and the sensor on the centre of mass give zero acceleration, and a spin about z gives zero x and y rates
//! (1e-3 in the sensor units, like the oscillator test). Skipped when Chrono was built without Chrono::Sensor.

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

#[test]
fn imu_gyroscope_loop_damps_the_spin_exponentially() {
    if omp::chrono::sensor_available() == 0 {
        eprintln!(
            "skipped: Chrono was built without Chrono::Sensor (reconfigure Chrono with -DCH_ENABLE_MODULE_SENSOR=ON)"
        );
        return;
    }
    let p = demo_id("sens_imu_gyro_damping_loop");
    let k = num_of(&p, "Damping", "gain");
    let inertia = match p.components.iter().find(|c| c.name == "Rotor").unwrap().params.get("inertia") {
        Some(Value::Vec3(v)) => v[2],
        other => panic!("inertia = {other:?}"),
    };
    let w0 = match p.components.iter().find(|c| c.name == "Rotor").unwrap().params.get("angvel") {
        Some(Value::Vec3(v)) => v[2],
        other => panic!("angvel = {other:?}"),
    };
    let tau_c = inertia / k.abs();
    assert!((tau_c - 0.5).abs() < 1e-12 && (w0 - 3.0).abs() < 1e-12, "example constants changed");
    let r = run(&p, 0);
    let t = r.time.clone();
    let t_end = t[t.len() - 1];
    assert!(t_end >= 1.99);

    // rotor speed against the exponential
    let w = channel(&r, "Rotor", "angular velocity z");
    let mut worst = 0.0_f64;
    for i in 0..t.len() {
        worst = worst.max((w[i] - w0 * (-t[i] / tau_c).exp()).abs());
    }
    assert!(worst < 0.02 * w0, "worst deviation {worst} rad/s (2 % of w0 = {})", 0.02 * w0);
    assert_rel_close(*w.last().unwrap(), w0 * (-t_end / tau_c).exp(), 0.15, "final spin (0.055 rad/s)");

    // the IMU gyroscope reads the same spin at its sample times; zero x / y rates and accelerations
    let (st, wz) = (channel(&r, "IMU", "sample time"), channel(&r, "IMU", "angular velocity z"));
    let (wx, wy) = (channel(&r, "IMU", "angular velocity x"), channel(&r, "IMU", "angular velocity y"));
    let (ax, ay, az) = (
        channel(&r, "IMU", "acceleration x"),
        channel(&r, "IMU", "acceleration y"),
        channel(&r, "IMU", "acceleration z"),
    );
    let mut n_samples = 0;
    for i in 0..st.len() {
        if st[i] < 0.02 {
            continue;
        }
        n_samples += 1;
        close(wz[i], w0 * (-st[i] / tau_c).exp(), 0.02 * w0, &format!("IMU wz at its sample time {}", st[i]));
        assert!(wx[i].abs() < 1e-3 && wy[i].abs() < 1e-3, "x / y rates {} {}", wx[i], wy[i]);
        assert!(
            ax[i].abs() < 1e-3 && ay[i].abs() < 1e-3 && az[i].abs() < 1e-3,
            "accelerations {} {} {}",
            ax[i],
            ay[i],
            az[i]
        );
    }
    // Output interval is 0.01 s over 2.0 s (201 frames); skipping st < 0.02 s leaves 198 frames.
    let expected_min = (((t_end - 0.02) / p.study.out_dt) as usize).saturating_sub(8);
    assert!(n_samples >= expected_min, "the IMU delivered only {n_samples} samples (expected >= {expected_min})");

    // monitor gains on the five other outputs stay at zero
    for (name, label) in [("AxMon", "ax"), ("AyMon", "ay"), ("AzMon", "az"), ("WxMon", "wx"), ("WyMon", "wy")] {
        let m = channel(&r, name, "out");
        assert!(
            m.iter().all(|x| x.abs() < 1e-3),
            "monitor {label} not zero (max {})",
            m.iter().fold(0.0_f64, |a, b| a.max(b.abs()))
        );
    }

    // torque: starts at K w0 and the angular impulse removes the angular momentum
    let tq = channel(&r, "Spin", "torque");
    let peak = tq.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    assert_rel_close(peak, k.abs() * w0, 0.05, "initial torque |K| w0");
    let mut impulse = 0.0;
    for i in 1..t.len() {
        impulse += 0.5 * (tq[i] + tq[i - 1]) * (t[i] - t[i - 1]);
    }
    let expected = inertia * (w0 - w[w.len() - 1]);
    assert_rel_close(impulse.abs(), expected, 0.03, "angular impulse = I (w0 - w_end)");
}
