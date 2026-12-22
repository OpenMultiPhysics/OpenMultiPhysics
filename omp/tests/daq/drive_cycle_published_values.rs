//! Drive-cycle traces against published cycle data and an energy sanity check with the traction-machine map.

use crate::common::measure;
use omp::studies::drive_cycle::*;
use omp::studies::effmap::*;

#[test]
fn published_cycle_durations_and_distances() {
    // WLTC class 3b (UN GTR 15): 1800 s, 23.262 km, 131.3 km/h maximum
    let w = DriveCycle::wltp_class3();
    assert_eq!(w.time.len(), 1801);
    assert_eq!(w.duration_s(), 1800.0);
    assert!((w.distance_m() / 1e3 - 23.262).abs() < 0.001 * 23.262, "WLTP distance {} km", w.distance_m() / 1e3);
    assert!((w.max_speed_kmh() - 131.3).abs() < 0.05);
    // FTP-75: 1874 s, 11.04 mi = 17.77 km
    let f = DriveCycle::ftp75();
    assert_eq!(f.duration_s(), 1874.0);
    assert!((f.distance_m() / 1e3 - 17.77).abs() < 0.005 * 17.77, "FTP-75 distance {} km", f.distance_m() / 1e3);
    // US06: 600 s, 8.01 mi = 12.89 km, 80.3 mph maximum
    let u = DriveCycle::us06();
    assert_eq!(u.duration_s(), 600.0);
    assert!((u.distance_m() / 1e3 - 12.89).abs() < 0.005 * 12.89, "US06 distance {} km", u.distance_m() / 1e3);
    assert!((u.max_speed_kmh() / 1.609_344 - 80.3).abs() < 0.1);
    // NEDC: 1180 s, 120 km/h maximum, about 11 km (idealized piecewise-linear phases)
    let n = DriveCycle::nedc();
    assert_eq!(n.duration_s(), 1180.0);
    assert!((n.max_speed_kmh() - 120.0).abs() < 1e-9, "NEDC maximum {} km/h", n.max_speed_kmh());
    let dn = n.distance_m() / 1e3;
    // Trapezoid sum of the 73 idealized phases of the cycle (4 x ECE-15 of 195 s + EUDC of 400 s, python3):
    // 10.798333 km, which is 1.9 % below the published 11.007 km (the straight ramps between phase end speeds
    // idealize the published speed trace).
    assert!((dn - 10.798_333).abs() < 1e-5, "NEDC distance {dn} km vs idealized phase sum 10.798333 km");
    assert!((dn - 11.007).abs() < 0.02 * 11.007, "NEDC distance {dn} km vs published 11.007 km (2 %)");
    assert!(
        DriveCycle::by_name("WLTP").is_some()
            && DriveCycle::by_name("ftp-75").is_some()
            && DriveCycle::by_name("xyz").is_none()
    );
}

#[test]
fn wltp_energy_with_the_traction_map() {
    let drive = MotorDrive::new(
        PmsmSpec::linear(4.0, 0.015, 0.2e-3, 0.6e-3, 0.095),
        DriveLimits { vdc: 400.0, k_u: 0.95, svpwm: true, i_max: 400.0 },
    );
    let map = compute_map(&drive, &EffMapSettings { speed_max_rpm: 12000.0, n_speed: 25, n_torque: 21 }).expect("map");
    let cycle = DriveCycle::wltp_class3();
    let car = VehicleSpec::default();
    let r = simulate_drive_cycle(&cycle, &car, &map).expect("simulation");
    assert!((r.total_distance_km - cycle.distance_m() / 1e3).abs() < 1e-9);
    assert!(r.limited_s < 30.0, "the machine covers (almost) the whole WLTP class 3: limited for {} s", r.limited_s);
    // Wheel traction energy from the vehicle road-load equation, evaluated here from the cycle trace without the
    // simulation code: F = m_eff a + m g c_rr + 0.5 rho C_d A v^2 on every 1 s interval (mean speed, a = dv/dt),
    // m_eff = m + m_rot + n_motors J_motor i^2 / r_w^2; standstill (v < 0.01 m/s and |a| < 1e-3 m/s^2) has no force.
    // The delivered traction energy plus the energy the machine could not deliver equals sum(F^+ v dt) exactly.
    let g = 9.80665;
    let m_eff = car.mass_kg
        + car.rotating_mass_kg
        + car.n_motors * car.motor_inertia * car.gear_ratio.powi(2) / car.wheel_radius_m.powi(2);
    let mut e_ref_j = 0.0;
    for k in 0..cycle.time.len() - 1 {
        let dt = cycle.time[k + 1] - cycle.time[k];
        let (v0, v1) = (cycle.speed_ms[k], cycle.speed_ms[k + 1]);
        let (v, a) = (0.5 * (v0 + v1), (v1 - v0) / dt);
        if v < 0.01 && a.abs() < 1e-3 {
            continue;
        }
        let roll = if v > 0.01 { car.mass_kg * g * car.c_rr } else { 0.0 };
        let f = m_eff * a + roll + 0.5 * car.rho_air * car.cd_a_m2 * v * v;
        if f > 0.0 {
            e_ref_j += f * v * dt;
        }
    }
    let wheel_wh_km = r.wheel_traction_wh / r.total_distance_km;
    let ref_wh_km = e_ref_j / 3600.0 / r.total_distance_km;
    measure("wltp_wheel_traction_wh_per_km", (r.wheel_traction_wh + r.unmet_wheel_wh) / r.total_distance_km, ref_wh_km);
    assert!(
        ((r.wheel_traction_wh + r.unmet_wheel_wh) / r.total_distance_km - ref_wh_km).abs() < 1e-9 * ref_wh_km,
        "wheel traction {wheel_wh_km} Wh/km (+ unmet {} Wh) vs road-load integral {ref_wh_km} Wh/km",
        r.unmet_wheel_wh
    );
    // plausibility: roughly 90 to 170 Wh/km for a 1650 kg car on class 3b (the integral above is the real check)
    assert!(wheel_wh_km > 90.0 && wheel_wh_km < 170.0, "wheel traction {wheel_wh_km} Wh/km");
    // Battery energy follows the power chain of the traces: p_bus = p_motor_in + aux, p_bat = p_bus / eta_d (drive)
    // or p_bus eta_c (charge), and the cycle energy is the sum over the 1 s intervals.
    let n_int = cycle.time.len() - 1;
    let (mut e_bat_wh, mut loss_wh) = (0.0, 0.0);
    for k in 0..n_int {
        let dt = r.time[k + 1] - r.time[k];
        let p_bus = r.motor_power_in_w[k] + car.aux_power_w;
        let p_bat = if p_bus >= 0.0 { p_bus / car.battery_eff_discharge } else { p_bus * car.battery_eff_charge };
        assert!((r.battery_power_w[k] - p_bat).abs() <= 1e-9 * p_bat.abs().max(1.0), "battery power at sample {k}");
        e_bat_wh += p_bat * dt / 3600.0;
        loss_wh += r.motor_loss_w[k] * dt / 3600.0;
    }
    measure("wltp_battery_wh_per_km", r.wh_per_km, e_bat_wh / r.total_distance_km);
    assert!(
        (r.battery_wh - e_bat_wh).abs() < 1e-9 * e_bat_wh.abs(),
        "battery {} Wh vs chain {e_bat_wh} Wh",
        r.battery_wh
    );
    assert!(
        (r.motor_loss_wh - loss_wh).abs() < 1e-9 * loss_wh.abs().max(1.0),
        "motor loss {} vs {loss_wh}",
        r.motor_loss_wh
    );
    assert!((r.auxiliary_wh - car.aux_power_w * r.duration_s / 3600.0).abs() < 1e-9 * r.auxiliary_wh);
    assert!(r.wh_per_km > wheel_wh_km * 0.7 && r.wh_per_km < 260.0, "battery {} Wh/km", r.wh_per_km);
    // Mean motor efficiency in traction = shaft energy / (shaft energy + loss) over the traction intervals
    // (wheel force > 0); the machine power is torque x speed x number of machines.
    let (mut shaft_j, mut loss_j) = (0.0, 0.0);
    for k in 0..n_int {
        if r.wheel_force_n[k] > 0.0 {
            let dt = r.time[k + 1] - r.time[k];
            let omega = r.motor_speed_rpm[k] * std::f64::consts::PI / 30.0;
            shaft_j += car.n_motors * r.motor_torque_nm[k] * omega * dt;
            loss_j += r.motor_loss_w[k] * dt;
        }
    }
    let eta_ref = shaft_j / (shaft_j + loss_j);
    measure("wltp_mean_motor_efficiency", r.mean_motor_efficiency, eta_ref);
    assert!(
        (r.mean_motor_efficiency - eta_ref).abs() < 1e-12, // the same sums in the same order: observed 0
        "mean motor efficiency {} vs trace recomputation {eta_ref}",
        r.mean_motor_efficiency
    );
    assert!(r.regen_wh > 0.0 && r.friction_brake_wh >= 0.0);
    assert!(r.mean_motor_efficiency > 0.8 && r.mean_motor_efficiency < 1.0, "{}", r.mean_motor_efficiency);
    // without regeneration the battery has to supply more
    let mut no_regen = VehicleSpec::default();
    no_regen.regen_share = 0.0;
    let r0 = simulate_drive_cycle(&cycle, &no_regen, &map).unwrap();
    assert!(r0.battery_wh > r.battery_wh + 0.5 * r.regen_wh, "{} vs {}", r0.battery_wh, r.battery_wh);
    // a heavier car needs more energy
    let mut heavy = VehicleSpec::default();
    heavy.mass_kg = 2200.0;
    assert!(simulate_drive_cycle(&cycle, &heavy, &map).unwrap().battery_wh > r.battery_wh);
    // constant speed check against the road load: 100 km/h, flat: wheel power = F·v
    let steady = DriveCycle::from_speed_kmh("steady", 1.0, &vec![100.0; 601]);
    let rs = simulate_drive_cycle(&steady, &car, &map).unwrap();
    let p_wheel = car.road_load_n(100.0 / 3.6) * (100.0 / 3.6);
    let wheel_wh = p_wheel * 600.0 / 3600.0;
    assert!((rs.wheel_traction_wh - wheel_wh).abs() < 0.02 * wheel_wh, "{} vs {wheel_wh}", rs.wheel_traction_wh);
}
