//! GPS feedback loop (Chrono::Sensor): the east offset of a GPS receiver on a cart (m = 2 kg, damper c = 8 N s/m to the ground, no
//! gravity) sets the force of a Linear Actuator through a Signal Sum, F = K (r - east) with K = 8 N/m and r = 0.4 m. Then
//! m x'' + c x' + K x = K r gives omega_n = sqrt(K/m) = 2 rad/s and zeta = c/(2 sqrt(K m)) = 1 (critical damping):
//!   x(t) = r (1 - (1 + omega_n t) exp(-omega_n t)),  x(5 s) = 0.3998 m,  no overshoot, F(0) = K r = 3.2 N, F -> 0.
//! The receiver holds each reading for 20 ms (50 Hz) and the loop adds a 1 ms hold, an extra delay of about 11 ms. It moves the
//! trajectory by under 1 % of r (the delay of 11 ms against the 0.5 s time constant), so the trajectory tolerance is 6 % of r
//! (generous, it still rejects a wrong gain or sign), the final position 1 %, and the peak below 1.05 r (critical damping with a small
//! delay does not overshoot noticeably). GPS channels at every sample: north 0, up 1 m (the cart height), altitude alt0 + 1 m,
//! latitude lat0, longitude lon0 + east/(R cos lat) with R = 6371 km; the monitor gains on the other five outputs read these same
//! values. Skipped when Chrono was built without Chrono::Sensor.

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

#[test]
fn gps_east_offset_loop_holds_the_cart_with_critical_damping() {
    if omp::chrono::sensor_available() == 0 {
        eprintln!(
            "skipped: Chrono was built without Chrono::Sensor (reconfigure Chrono with -DCH_ENABLE_MODULE_SENSOR=ON)"
        );
        return;
    }
    let p = demo_id("sens_gps_position_hold_loop");
    let (m, c, kk) = (num_of(&p, "Cart", "mass"), num_of(&p, "Damper", "c"), -num_of(&p, "Error", "s1"));
    let r_set = num_of(&p, "Error", "bias") / kk;
    let (lat0, lon0, alt0) = (num_of(&p, "GPS", "lat0"), num_of(&p, "GPS", "lon0"), num_of(&p, "GPS", "alt0"));
    let wn = (kk / m).sqrt();
    assert!(
        (wn - 2.0).abs() < 1e-12 && (c / (2.0 * (kk * m).sqrt()) - 1.0).abs() < 1e-12 && (r_set - 0.4).abs() < 1e-12,
        "example constants changed"
    );
    let x_exact = |t: f64| r_set * (1.0 - (1.0 + wn * t) * (-wn * t).exp());
    let r = run(&p, 0);
    let t = r.time.clone();
    assert!(t[t.len() - 1] >= 4.99);

    // cart trajectory
    let x = channel(&r, "Cart", "position x");
    let mut worst = 0.0_f64;
    for i in 0..t.len() {
        worst = worst.max((x[i] - x_exact(t[i])).abs());
    }
    assert!(worst < 0.06 * r_set, "worst deviation {worst} m (6 % of r = {} m)", 0.06 * r_set);
    assert_rel_close(*x.last().unwrap(), x_exact(5.0), 0.01, "final position");
    assert!(x.iter().all(|&v| v < 1.05 * r_set), "overshoot: peak {}", x.iter().cloned().fold(f64::MIN, f64::max));
    // actuator force: starts at K r and decays to zero
    let fo = channel(&r, "Drive", "force");
    let peak = fo.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    assert_rel_close(peak, kk * r_set, 0.05, "peak actuator force K r");
    assert!(fo.last().unwrap().abs() < 0.05, "final force {} N", fo.last().unwrap());

    // GPS readings at every sample
    let (st, east, north, up) = (
        channel(&r, "GPS", "sample time"),
        channel(&r, "GPS", "east"),
        channel(&r, "GPS", "north"),
        channel(&r, "GPS", "up"),
    );
    let (lat, lon, alt) =
        (channel(&r, "GPS", "latitude"), channel(&r, "GPS", "longitude"), channel(&r, "GPS", "altitude"));
    let mut n_samples = 0;
    for i in 0..st.len() {
        if st[i] < 0.05 {
            continue;
        }
        n_samples += 1;
        close(east[i], x_exact(st[i]), 0.06 * r_set, &format!("GPS east at its sample time {}", st[i]));
        close(north[i], 0.0, 1e-6, "GPS north");
        close(up[i], 1.0, 1e-6, "GPS up");
        close(alt[i], alt0 + 1.0, 1e-6, "GPS altitude");
        close(lat[i], lat0, 1e-9, "GPS latitude");
        let lon_exact = lon0 + (east[i] / (6_371_000.0 * lat0.to_radians().cos())).to_degrees();
        close(lon[i], lon_exact, 1e-8, "GPS longitude");
    }
    assert!(n_samples > 200, "the GPS delivered only {n_samples} samples");

    // monitor gains on the other five outputs (unity gain: same values, within one hold)
    let e = t.len() - 1;
    for (name, expected, tol) in [
        ("LatMon", lat[lat.len() - 1], 1e-9),
        ("AltMon", alt0 + 1.0, 1e-6),
        ("NorthMon", 0.0, 1e-6),
        ("UpMon", 1.0, 1e-6),
        ("LonMon", lon[lon.len() - 1], 1e-7),
    ] {
        close(channel(&r, name, "out")[e], expected, tol, name);
    }
}
