//! IMU and GPS on a spring-mass oscillator (Chrono::Sensor): a cart of 2 kg on a 50 N/m spring released 0.5 m from
//! equilibrium moves as x(t) = 0.5 cos(5 t). The accelerometer reads the specific force (a_x = -25 x, a_z = +g because the
//! guide carries the weight), the gyroscope zero, and the GPS the east offset x(t), north 0, up = the cart height 1 m.
//! Skipped when Chrono was built without Chrono::Sensor.

use crate::common::*;

#[test]
fn imu_and_gps_read_a_spring_mass_oscillator() {
    if !crate::common::require_or_skip("OMP_REQUIRE_SENSOR", omp::chrono::sensor_available() != 0, "Chrono::Sensor") {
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


// Chrono::Sensor dynamic IMU and GPS tracking
mod merged_sensor_imu_gps_tracking {
    use omp::chrono::{BodySpec, Sim, sensor_available};

    #[test]
    fn sensor_imu_and_gps_dynamic_tracking() {
        let avail = sensor_available();
        if !crate::common::require_or_skip("OMP_REQUIRE_SENSOR", avail >= 1, "Chrono::Sensor") {
            return;
        }

        let g = 9.81_f64;
        let z0 = 100.0_f64;
        let omega_z = 2.0_f64;
        let gps_ref = [-89.400_f64, 43.073_f64, 260.0_f64]; // [lon_deg, lat_deg, alt_m]

        let mut sim = Sim::new(false).expect("create Sim");
        sim.set_gravity([0.0, 0.0, -g]);

        // Free-falling symmetric sphere spinning steadily around z
        let fall_body = sim
            .body_add(&BodySpec {
                shape: 1, // sphere
                dims: [0.1, 0.1, 0.1],
                mass_mode: 1,
                mass: 1.0,
                pos: [0.0, 0.0, z0],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.0, 0.0, 0.0],
                angvel: [0.0, 0.0, omega_z],
                fixed: false,
                collide: false,
                ..BodySpec::default()
            })
            .expect("add falling body");

        // Stationary reference body to verify +1g specific acceleration under gravity
        let fixed_body = sim
            .body_add(&BodySpec {
                shape: 0,
                dims: [0.2, 0.2, 0.2],
                pos: [0.0, 0.0, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                fixed: true,
                collide: false,
                ..BodySpec::default()
            })
            .expect("add fixed body");

        sim.sensor_manager_init(1, false).expect("sensor_manager_init");

        let id_q = [1.0, 0.0, 0.0, 0.0];
        let acc_fall =
            sim.sensor_add_imu(0, fall_body, 100.0, [0.0; 3], id_q, None, None).expect("add falling accelerometer");
        let gyro_fall = sim.sensor_add_imu(1, fall_body, 100.0, [0.0; 3], id_q, None, None).expect("add falling gyroscope");
        let gps_fall = sim.sensor_add_gps(fall_body, 50.0, [0.0; 3], id_q, gps_ref, None).expect("add falling GPS");
        let acc_fixed =
            sim.sensor_add_imu(0, fixed_body, 100.0, [0.0; 3], id_q, None, None).expect("add fixed accelerometer");

        sim.initialize().expect("initialize");
        sim.sensor_update().expect("initial sensor_update");

        let gps0 = sim.sensor_get_gps(gps_fall).expect("sensor_get_gps initial").expect("initial GPS buffer at t=0");
        let expected_alt0 = gps_ref[2] + z0;
        assert!(
            (gps0[2] - expected_alt0).abs() < 1e-3,
            "initial GPS altitude {:.4} m vs expected {:.4} m",
            gps0[2],
            expected_alt0
        );

        // Step 0.2 s at dt = 1 ms (200 steps -> 0.5% first-order Euler discretization bias on 0.5*g*t^2)
        let dt = 1e-3_f64;
        let n_steps = 200usize;
        for _ in 0..n_steps {
            sim.step(dt).expect("step");
            sim.sensor_update().expect("sensor_update");
        }

        // 1. Free-falling accelerometer reads ~0 specific force (a - g = 0)
        let af = sim.sensor_get_imu(acc_fall).expect("get falling accel").expect("falling accel sample");
        let af_mag = (af[0] * af[0] + af[1] * af[1] + af[2] * af[2]).sqrt();
        assert!(
            af_mag < 0.05,
            "free-fall accelerometer specific force |a - g| = {af_mag:.4} m/s^2 (vec={af:?}), expected ~0"
        );

        // 2. Stationary accelerometer reads [0, 0, +g] (+9.81 m/s^2 upward specific force)
        let as_ = sim.sensor_get_imu(acc_fixed).expect("get fixed accel").expect("fixed accel sample");
        assert!(
            (as_[2] - g).abs() < 0.05 && as_[0].abs() < 0.05 && as_[1].abs() < 0.05,
            "stationary accelerometer = [{:.4}, {:.4}, {:.4}] m/s^2, expected [0, 0, +{g}]",
            as_[0],
            as_[1],
            as_[2]
        );

        // 3. Gyroscope reports constant spin [0, 0, omega_z]
        let gf = sim.sensor_get_imu(gyro_fall).expect("get falling gyro").expect("falling gyro sample");
        assert!(
            (gf[2] - omega_z).abs() < 1e-2 && gf[0].abs() < 1e-2 && gf[1].abs() < 1e-2,
            "falling gyroscope = [{:.4}, {:.4}, {:.4}] rad/s, expected [0, 0, {omega_z}]",
            gf[0],
            gf[1],
            gf[2]
        );

        // 4. GPS altitude drops by 0.5 * g * t_gps^2
        let gps_end = sim.sensor_get_gps(gps_fall).expect("get final GPS").expect("final GPS sample");
        let t_gps = gps_end[3];
        assert!((t_gps - 0.2).abs() < 0.025, "final GPS timestamp {t_gps:.4} s not near t_end = 0.2 s");
        let alt_drop = gps0[2] - gps_end[2];
        let drop_exact = 0.5 * g * t_gps * t_gps;
        let rel_err = (alt_drop - drop_exact).abs() / drop_exact;
        assert!(
            rel_err < 0.02,
            "GPS altitude drop {alt_drop:.6} m vs 0.5*g*t^2 = {drop_exact:.6} m at t={t_gps:.4} s (rel err {:.2}%)",
            100.0 * rel_err
        );
        assert!(
            (gps_end[0] - gps_ref[1]).abs() < 1e-5 && (gps_end[1] - gps_ref[0]).abs() < 1e-5,
            "GPS lat/lon drifted during vertical fall: ({:.6}, {:.6}) vs ref ({:.6}, {:.6})",
            gps_end[0],
            gps_end[1],
            gps_ref[1],
            gps_ref[0]
        );
    }

}
