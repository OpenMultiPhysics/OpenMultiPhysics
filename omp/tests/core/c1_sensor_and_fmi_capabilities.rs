//! Chrono::Sensor dynamic IMU/GPS tracking and optional module availability queries
//! (`sensor_available`, `fmi_available`, `tdpf_available`).
//!
//! # Reference
//! 1. **Free-falling rigid body with IMU + GPS** ($g = 9.81\text{ m/s}^2$, $z_0 = 100\text{ m}$,
//!    $\boldsymbol{\omega}_0 = [0, 0, 2.0]\text{ rad/s}$, symmetric sphere, $t = 0.2\text{ s}$ at
//!    $\Delta t = 1\text{ ms}$):
//!    - **Accelerometer (`ChAccelerometerSensor`)**: measures specific force
//!      $\mathbf{f} = \mathbf{R}^T(\mathbf{a} - \mathbf{g})$. On a free-falling body ($\mathbf{a} = \mathbf{g}$),
//!      $\mathbf{f} = \mathbf{0}$ (equivalence principle). On a stationary fixed body ($\mathbf{a} = \mathbf{0}$),
//!      $\mathbf{f} = [0, 0, +g] = [0, 0, +9.81]\text{ m/s}^2$.
//!    - **Gyroscope (`ChGyroscopeSensor`)**: measures local angular velocity $\boldsymbol{\omega} = [0, 0, 2.0]\text{ rad/s}$
//!      (conserved in torque-free spin about a principal axis of a symmetric sphere).
//!    - **GPS (`ChGPSSensor`)**: altitude drops by $\Delta z = \frac{1}{2} g t^2 = 0.1962\text{ m}$
//!      at $t = 0.2\text{ s}$ while latitude/longitude remain at the reference point.
//!      First-order linearized Euler discretization on $N = 200$ steps has exact bias $1/N = 0.5\%$;
//!      tolerance 2 % relative.
//! 2. **Capability & error-path probes**: verifies `sensor_available()` $\in \{0, 1, 2\}$,
//!    `fmi_available()`, and `tdpf_available()` return cleanly, and invalid/unavailable calls to
//!    `tdpf_create` / `FmiInstance::load` return `Err(...)` instead of crashing.

use omp::chrono::{
    BodySpec, FmiInstance, Sim, fmi_available, sensor_available, tdpf_available,
};

#[test]
fn sensor_imu_and_gps_dynamic_tracking() {
    let avail = sensor_available();
    if avail < 1 {
        eprintln!("skipped: Chrono::Sensor unavailable");
        assert!(
            std::env::var("OMP_REQUIRE_SENSOR").as_deref() != Ok("1"),
            "OMP_REQUIRE_SENSOR=1 is set, but Chrono::Sensor is unavailable (sensor_available() == 0)"
        );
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

    sim.sensor_manager_init(1, false)
        .expect("sensor_manager_init");

    let id_q = [1.0, 0.0, 0.0, 0.0];
    let acc_fall = sim
        .sensor_add_imu(0, fall_body, 100.0, [0.0; 3], id_q, None, None)
        .expect("add falling accelerometer");
    let gyro_fall = sim
        .sensor_add_imu(1, fall_body, 100.0, [0.0; 3], id_q, None, None)
        .expect("add falling gyroscope");
    let gps_fall = sim
        .sensor_add_gps(fall_body, 50.0, [0.0; 3], id_q, gps_ref, None)
        .expect("add falling GPS");
    let acc_fixed = sim
        .sensor_add_imu(0, fixed_body, 100.0, [0.0; 3], id_q, None, None)
        .expect("add fixed accelerometer");

    sim.initialize().expect("initialize");
    sim.sensor_update().expect("initial sensor_update");

    let gps0 = sim
        .sensor_get_gps(gps_fall)
        .expect("sensor_get_gps initial")
        .expect("initial GPS buffer at t=0");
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
    let af = sim
        .sensor_get_imu(acc_fall)
        .expect("get falling accel")
        .expect("falling accel sample");
    let af_mag = (af[0] * af[0] + af[1] * af[1] + af[2] * af[2]).sqrt();
    assert!(
        af_mag < 0.05,
        "free-fall accelerometer specific force |a - g| = {af_mag:.4} m/s^2 (vec={af:?}), expected ~0"
    );

    // 2. Stationary accelerometer reads [0, 0, +g] (+9.81 m/s^2 upward specific force)
    let as_ = sim
        .sensor_get_imu(acc_fixed)
        .expect("get fixed accel")
        .expect("fixed accel sample");
    assert!(
        (as_[2] - g).abs() < 0.05 && as_[0].abs() < 0.05 && as_[1].abs() < 0.05,
        "stationary accelerometer = [{:.4}, {:.4}, {:.4}] m/s^2, expected [0, 0, +{g}]",
        as_[0],
        as_[1],
        as_[2]
    );

    // 3. Gyroscope reports constant spin [0, 0, omega_z]
    let gf = sim
        .sensor_get_imu(gyro_fall)
        .expect("get falling gyro")
        .expect("falling gyro sample");
    assert!(
        (gf[2] - omega_z).abs() < 1e-2 && gf[0].abs() < 1e-2 && gf[1].abs() < 1e-2,
        "falling gyroscope = [{:.4}, {:.4}, {:.4}] rad/s, expected [0, 0, {omega_z}]",
        gf[0],
        gf[1],
        gf[2]
    );

    // 4. GPS altitude drops by 0.5 * g * t_gps^2
    let gps_end = sim
        .sensor_get_gps(gps_fall)
        .expect("get final GPS")
        .expect("final GPS sample");
    let t_gps = gps_end[3];
    assert!(
        (t_gps - 0.2).abs() < 0.025,
        "final GPS timestamp {t_gps:.4} s not near t_end = 0.2 s"
    );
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

#[test]
fn fmi_and_tdpf_availability_queries() {
    let s_avail = sensor_available();
    let f_avail = fmi_available();
    let t_avail = tdpf_available();

    assert!(
        (0..=2).contains(&s_avail),
        "sensor_available() returned out-of-range status code {s_avail} (expected 0..=2)"
    );

    // When TDPF is unavailable (or given a nonexistent H5 path), tdpf_create must return Err cleanly.
    let mut sim = Sim::new(false).expect("create Sim");
    let tdpf_res = sim.tdpf_create("nonexistent_hydro_data_file.h5", 0.01);
    assert!(
        tdpf_res.is_err(),
        "tdpf_create should return Err for unavailable module or nonexistent H5 (tdpf_available={t_avail})"
    );
    let tdpf_err = tdpf_res.unwrap_err();
    assert!(
        !tdpf_err.is_empty(),
        "tdpf_create returned empty error string"
    );

    // Similarly, FmiInstance::load on a nonexistent FMU must return Err cleanly without crashing.
    let fmi_res = FmiInstance::load(None, "probe_fmu", "nonexistent_model.fmu", "");
    assert!(
        fmi_res.is_err(),
        "FmiInstance::load should return Err for unavailable module or nonexistent FMU (fmi_available={f_avail})"
    );
    let fmi_err = fmi_res.err().unwrap();
    assert!(
        !fmi_err.is_empty(),
        "FmiInstance::load returned empty error string"
    );
}
