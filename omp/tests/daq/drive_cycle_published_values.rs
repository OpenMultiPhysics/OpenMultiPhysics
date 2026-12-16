//! Drive-cycle traces against published cycle data and an energy sanity check with the traction-machine map.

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
    assert!(dn > 10.5 && dn < 11.2, "NEDC distance {dn} km");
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
    // wheel energy per km of a 1650 kg car on class 3b: roughly 90 to 160 Wh/km
    let wheel_wh_km = r.wheel_traction_wh / r.total_distance_km;
    assert!(wheel_wh_km > 90.0 && wheel_wh_km < 170.0, "wheel traction {wheel_wh_km} Wh/km");
    // battery energy: wheel traction + losses + auxiliaries - regeneration, within the efficiency chain
    assert!(r.wh_per_km > wheel_wh_km * 0.7 && r.wh_per_km < 260.0, "battery {} Wh/km", r.wh_per_km);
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
