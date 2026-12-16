//! IMU and GPS on a spring-mass oscillator (Chrono::Sensor): a cart of 2 kg on a 50 N/m spring released 0.5 m from
//! equilibrium moves as x(t) = 0.5 cos(5 t). The accelerometer reads the specific force (a_x = -25 x, a_z = +g because the
//! guide carries the weight), the gyroscope zero, and the GPS the east offset x(t), north 0, up = the cart height 1 m.
//! Skipped when Chrono was built without Chrono::Sensor.

use crate::common::*;

#[test]
fn imu_and_gps_read_a_spring_mass_oscillator() {
    if omp::chrono::sensor_available() == 0 {
        eprintln!(
            "skipped: Chrono was built without Chrono::Sensor (reconfigure Chrono with -DCH_ENABLE_MODULE_SENSOR=ON)"
        );
        return;
    }
    let p = demo_id("sens_imu_gps_spring_mass");
    let r = run(&p, 0);
    let x = |t: f64| 0.5 * (5.0 * t).cos();
    // the cart itself follows the analytic solution (small first-order error of the integrator)
    let (t, xc) = (&r.time, channel(&r, "Cart", "position x"));
    for (ti, xi) in t.iter().zip(&xc) {
        assert!((xi - x(*ti)).abs() < 5e-3, "cart x {xi} vs {} at t = {ti}", x(*ti));
    }
    // IMU: held samples with their time stamps
    let (st, ax, ay, az) = (
        channel(&r, "IMU", "sample time"),
        channel(&r, "IMU", "acceleration x"),
        channel(&r, "IMU", "acceleration y"),
        channel(&r, "IMU", "acceleration z"),
    );
    let (wx, wy, wz) = (
        channel(&r, "IMU", "angular velocity x"),
        channel(&r, "IMU", "angular velocity y"),
        channel(&r, "IMU", "angular velocity z"),
    );
    let mut n = 0;
    for i in 0..st.len() {
        if st[i] < 0.05 {
            continue;
        }
        n += 1;
        assert!((ax[i] + 25.0 * x(st[i])).abs() < 0.3, "a_x {} vs {} at t = {}", ax[i], -25.0 * x(st[i]), st[i]);
        assert!(ay[i].abs() < 1e-3, "a_y {}", ay[i]);
        assert!((az[i] - 9.81).abs() < 0.05, "a_z {} vs g", az[i]);
        assert!(
            wx[i].abs() < 1e-4 && wy[i].abs() < 1e-4 && wz[i].abs() < 1e-4,
            "gyroscope {} {} {}",
            wx[i],
            wy[i],
            wz[i]
        );
    }
    assert!(n > 100, "the IMU delivered only {n} samples");
    // GPS: east offset, north and up, longitude from the spherical conversion
    let (gt, east, north, up, lon, lat) = (
        channel(&r, "GPS", "sample time"),
        channel(&r, "GPS", "east"),
        channel(&r, "GPS", "north"),
        channel(&r, "GPS", "up"),
        channel(&r, "GPS", "longitude"),
        channel(&r, "GPS", "latitude"),
    );
    let mut m = 0;
    for i in 0..gt.len() {
        if gt[i] < 0.05 {
            continue;
        }
        m += 1;
        assert!((east[i] - x(gt[i])).abs() < 5e-3, "east {} vs {} at t = {}", east[i], x(gt[i]), gt[i]);
        assert!(north[i].abs() < 1e-6, "north {}", north[i]);
        assert!((up[i] - 1.0).abs() < 1e-6, "up {}", up[i]);
        let lon_exact = -89.4 + (east[i] / (6_371_000.0 * 43.07f64.to_radians().cos())).to_degrees();
        assert!((lon[i] - lon_exact).abs() < 1e-8, "longitude {} vs {lon_exact}", lon[i]);
        assert!((lat[i] - 43.07).abs() < 1e-9, "latitude {}", lat[i]);
    }
    assert!(m > 40, "the GPS delivered only {m} samples");
}
