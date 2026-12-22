//! Chassis and steering templates of an assembled vehicle: every file of the `veh_chassis` and `veh_steering` options
//! `file` is built into the Chrono::Vehicle JSON vehicle that references it (see `options_rig.rs`; the files that no
//! vehicle references go into a vehicle of the same family or, for the tracked-vehicle hulls, into the MAN 10 t truck).
//!
//! Chassis: a vehicle parked on flat ground carries its weight on its tires, ΣF_z = m g. Two runs of the same vehicle
//! that differ only in the chassis file therefore differ by g (m_1 - m_2), where the chassis mass is the sum of the
//! non-void components of the file. The suspensions and the steering are moved along the chassis so that the centre of
//! mass of the chassis stays at the same place between the axles. The reference chassis is the chassis of the vehicle
//! itself, or, for a file that is that chassis, the lighter or heavier chassis (from a fixed list) with the nearest
//! mass that differs from it by at least 25 %. The mean of ΣF_z over 7-10 s (the vehicle is dropped 0.15 m and a
//! soft or heavy one is still bouncing at 2 s) must reproduce the difference to 2e-3 of the weight (the error is at
//! most about 1e-3 of the weight over the 27 rows (the largest absolute errors are 21 N for the van, 103 N for the bus
//! and 8 N for the Gator utility vehicle, the residual oscillation of a soft suspension; the others are below 4e-4), and the difference of the masses must be at least 8 %
//! of the weight so that the check can resolve it.
//!
//! Steering: a parked vehicle whose steering input is ramped to +0.5, held, and then to +1 (full lock, left) turns its
//! steered wheels to the left (positive angle) and in proportion to the input: the mean angle of the left and right
//! wheel at input 0.5 is 0.5 of that at input 1, within ±0.1 of the ratio (rack, pitman-arm and rotary-arm linkages
//! are linear to first order; the sine of the linkage geometry makes the ratio 0.47 at the largest lock angle of the
//! files, 0.78 rad; the worst row that passes is the rotary-arm file of the city bus, 0.438, which is the geometry of that
//! linkage and suspension, so that the limit stays at 0.1). The "Maximum Steering Angle" of the vehicle file is a documentation field that the vehicle
//! builder does not use: the measured full-lock angle is recorded against it (`measure`) but not asserted, because
//! the 18 files that steer range from -53 % to +65 % of it (one vehicle file carries a placeholder of 0.43 degrees), with
//! no relation that a closed form would explain.

use super::options_rig::*;
use crate::common::*;
use std::collections::HashMap;

/// Chassis files used as the reference when a file is the chassis of its own vehicle.
const REFERENCE_CHASSIS: &[&str] = &[
    "hmmwv/chassis/HMMWV_Chassis.json",
    "MAN/chassis/MAN_5t_Chassis.json",
    "mtv/chassis/FMTV_Chassis.json",
    "gator/json/Gator_Chassis.json",
    "sedan/chassis/Sedan_Chassis.json",
    "uaz/chassis/UAZBUS_Chassis.json",
    "citybus/chassis/CityBus_Chassis.json",
    "duro/chassis/duro_chassis.json",
    "gclass/chassis/G500_Chassis.json",
];

/// Mean ΣF_z of `home` with the chassis `file` (suspensions shifted by the centre-of-mass offset to the home chassis).
fn weight_with(home: &str, file: &str, cache: &mut HashMap<(String, String), f64>) -> f64 {
    let key = (home.to_string(), file.to_string());
    if let Some(v) = cache.get(&key) {
        return *v;
    }
    let mut rig = Rig::from_vehicle(home);
    let (_, c_home) = chassis_mass_com(&rig.chassis);
    let (_, c) = chassis_mass_com(file);
    rig.chassis = file.to_string();
    rig.shift_x(c - c_home);
    let fz = settle_fz(&rig);
    cache.insert(key, fz);
    fz
}

fn chassis_row(row: &(&str, &str, &str, &str), cache: &mut HashMap<(String, String), f64>) {
    let &(_, _, opt, home) = row;
    let base = Rig::from_vehicle(home);
    let (mx, _) = chassis_mass_com(opt);
    let reference = if base.chassis != opt {
        base.chassis.clone()
    } else {
        // nearest mass that is at least 25 % lighter, else the nearest that is at least 25 % heavier
        let pick = |light: bool| {
            REFERENCE_CHASSIS
                .iter()
                .map(|f| (f.to_string(), chassis_mass_com(f).0))
                .filter(|(f, m)| f != opt && if light { *m <= 0.75 * mx } else { *m >= 1.25 * mx })
                .min_by(|a, b| (a.1 - mx).abs().partial_cmp(&(b.1 - mx).abs()).unwrap())
        };
        pick(true).or_else(|| pick(false)).unwrap_or_else(|| panic!("{opt}: no reference chassis")).0
    };
    let (mr, _) = chassis_mass_com(&reference);
    let f_opt = weight_with(home, opt, cache);
    let f_ref = weight_with(home, &reference, cache);
    let tag = format!("chassis:{opt} on {home}");
    let want = G * (mx - mr);
    measure(&format!("{tag} dFz"), f_opt - f_ref, want);
    measure(&format!("{tag} dFz error / weight"), ((f_opt - f_ref) - want).abs() / f_opt, 0.0);
    assert!(
        want.abs() >= 0.08 * f_opt,
        "{tag}: mass difference to {reference} ({:.0} kg) is too small to resolve (weight {:.0} N)",
        mx - mr,
        f_opt
    );
    assert!(
        ((f_opt - f_ref) - want).abs() <= 2e-3 * f_opt,
        "{tag}: ΣFz difference {:.0} N vs g (m - m_ref) = {want:.0} N (m = {mx:.0} kg, {reference}: {mr:.0} kg, weight {f_opt:.0} N)",
        f_opt - f_ref
    );
}

fn steering_row(row: &(&str, &str, &str, &str)) {
    let (half, full, tag) = steer_angles(row);
    assert!(full > 0.0, "{tag}: full left input gives a mean steer angle of {full} rad (half input: {half} rad)");
    let ratio = (half / full) / 0.5;
    assert!(
        (0.80..=1.20).contains(&ratio),
        "{tag}: normalized steer angle ratio (angle(0.5)/angle(1))/0.5 is {ratio:.3} (expected [0.80, 1.20])"
    );
}

/// Mean front steer angle [rad] at the steering inputs 0.5 and 1 of the parked vehicle `home` with the steering file
/// of the row, and the label of the row.
fn steer_angles(row: &(&str, &str, &str, &str)) -> (f64, f64, String) {
    let &(kind, key, opt, home) = row;
    let mut rig = Rig::from_vehicle(home);
    rig.set(kind, key, opt);
    let k = rig.steers.iter().position(|s| s.file == opt).unwrap_or(0) as i64;
    let a = rig.axles.iter().position(|a| a.steer == k).unwrap_or_else(|| panic!("no axle uses steering {k}"));
    let drive = Drive {
        throttle: FnSpec::Const { v: 0.0 },
        steering: FnSpec::Table { pts: vec![[0.0, 0.0], [0.4, 0.0], [1.0, 0.5], [1.4, 0.5], [2.0, 1.0], [10.0, 1.0]] },
        braking: FnSpec::Const { v: 1.0 },
    };
    let sim = Sim { z0: rig.z0(), speed: 0.0, dt: 2e-3, t_end: 2.5, out_dt: 0.05 };
    let r = run(&project(&rig, &sim, drive), 0);
    let mean_angle = |t0: f64, t1: f64| -> f64 {
        let l = mean(&window(&r, &format!("wheel {}L steer angle", a + 1), t0, t1).1);
        let rr = mean(&window(&r, &format!("wheel {}R steer angle", a + 1), t0, t1).1);
        0.5 * (l + rr)
    };
    let (half, full) = (mean_angle(1.25, 1.4), mean_angle(2.35, 2.5));
    let lock = rig.max_steer.to_radians();
    let tag = format!("steering:{opt} on {home}");
    measure(&format!("{tag} mean steer angle"), full, lock);
    measure(&format!("{tag} angle(0.5) / angle(1)"), half / full, 0.5);
    (half, full, tag)
}

fn home_label(row: &(&str, &str, &str, &str)) -> String {
    format!("{} / {}: {} (vehicle {})", row.0, row.1, row.2, row.3)
}

const CHASSIS_ROWS_1: &[(&str, &str, &str, &str)] = &[
        ("veh_chassis", "file", "M113/chassis/M113_Chassis.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_chassis", "file", "M113/chassis/M113_Chassis_box.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_chassis", "file", "M113/chassis/M113_Chassis_mesh.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_chassis", "file", "M113_RS/chassis/M113_Chassis.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_chassis", "file", "MAN/chassis/MAN_10t_Chassis.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_chassis", "file", "MAN/chassis/MAN_5t_Chassis.json", "MAN/vehicle/MAN_5t_Vehicle_4WD.json"),
        ("veh_chassis", "file", "MAN/chassis/MAN_7t_Chassis.json", "MAN/vehicle/MAN_7t_Vehicle_6WD.json"),
        ("veh_chassis", "file", "Marder/chassis/chassis.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_chassis", "file", "Nissan_Patrol/json/suv_Chassis.json", "Nissan_Patrol/json/suv_Vehicle.json"),
];

const CHASSIS_ROWS_2: &[(&str, &str, &str, &str)] = &[
        ("veh_chassis", "file", "Polaris/Polaris_Chassis.json", "Polaris/Polaris.json"),
        ("veh_chassis", "file", "Polaris/Polaris_Chassis_Variant.json", "Polaris/Polaris.json"),
        ("veh_chassis", "file", "VW_microbus/json/van_Chassis.json", "VW_microbus/json/van_Vehicle.json"),
        ("veh_chassis", "file", "articulated_chassis/ACV_FrontChassis.json", "articulated_chassis/ACV_Vehicle.json"),
        ("veh_chassis", "file", "audi/json/audi_Chassis.json", "audi/json/audi_Vehicle.json"),
        ("veh_chassis", "file", "citybus/chassis/CityBus_Chassis.json", "citybus/vehicle/CityBus_Vehicle.json"),
        ("veh_chassis", "file", "duro/chassis/duro_chassis.json", "duro/vehicle/duro_vehicle.json"),
        ("veh_chassis", "file", "fmi/wheeled_vehicle/Chassis.json", "fmi/wheeled_vehicle/Vehicle.json"),
        ("veh_chassis", "file", "fmi/wheeled_vehicle_ptrain/Chassis.json", "fmi/wheeled_vehicle_ptrain/Vehicle.json"),
];

const CHASSIS_ROWS_3: &[(&str, &str, &str, &str)] = &[
        ("veh_chassis", "file", "gator/json/Gator_Chassis.json", "gator/json/Gator_Vehicle.json"),
        ("veh_chassis", "file", "gclass/chassis/G500_Chassis.json", "gclass/vehicle/G500_Vehicle.json"),
        ("veh_chassis", "file", "generic/chassis/Chassis.json", "generic/vehicle/Vehicle_DoubleWishbones.json"),
        ("veh_chassis", "file", "mtv/chassis/FMTV_Chassis.json", "mtv/vehicle/MTV_Vehicle_WalkingBeam.json"),
        ("veh_chassis", "file", "sedan/chassis/Sedan_Chassis.json", "sedan/vehicle/Sedan_Vehicle.json"),
        ("veh_chassis", "file", "truck/json/truck_Chassis.json", "truck/json/truck_Vehicle.json"),
        ("veh_chassis", "file", "uaz/chassis/UAZ469_Chassis.json", "uaz/vehicle/UAZ469_Vehicle.json"),
        ("veh_chassis", "file", "uaz/chassis/UAZBUS_Chassis.json", "uaz/vehicle/UAZBUS_SAEVehicle.json"),
];

#[test]
fn chassis_files_set_the_vehicle_weight_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let cache = std::cell::RefCell::new(HashMap::new());
    sweep("veh_chassis file", CHASSIS_ROWS_1, home_label, |row| chassis_row(row, &mut cache.borrow_mut()));
}

#[test]
fn chassis_files_set_the_vehicle_weight_part_2() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let cache = std::cell::RefCell::new(HashMap::new());
    sweep("veh_chassis file", CHASSIS_ROWS_2, home_label, |row| chassis_row(row, &mut cache.borrow_mut()));
}

#[test]
fn chassis_files_set_the_vehicle_weight_part_3() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let cache = std::cell::RefCell::new(HashMap::new());
    sweep("veh_chassis file", CHASSIS_ROWS_3, home_label, |row| chassis_row(row, &mut cache.borrow_mut()));
}

const STEERING_ROWS_1: &[(&str, &str, &str, &str)] = &[
        ("veh_steering", "file", "MAN/steering/MAN_10t_RotaryArm2.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_steering", "file", "MAN/steering/MAN_5t_RotaryArm.json", "MAN/vehicle/MAN_10t_Vehicle_8WD.json"),
        ("veh_steering", "file", "Nissan_Patrol/json/suv_PitmanArm.json", "Nissan_Patrol/json/suv_Vehicle.json"),
        ("veh_steering", "file", "Polaris/Polaris_PitmanArm.json", "Polaris/Polaris.json"),
        ("veh_steering", "file", "VW_microbus/json/van_RackPinion.json", "VW_microbus/json/van_Vehicle.json"),
        ("veh_steering", "file", "audi/json/audi_RackPinion.json", "audi/json/audi_Vehicle.json"),
        ("veh_steering", "file", "citybus/steering/CityBus_RotaryArm.json", "citybus/vehicle/CityBus_Vehicle.json"),
        ("veh_steering", "file", "duro/steering/duro_steering.json", "duro/vehicle/duro_vehicle.json"),
        ("veh_steering", "file", "fmi/wheeled_vehicle/PitmanArm.json", "fmi/wheeled_vehicle/Vehicle.json"),
        ("veh_steering", "file", "fmi/wheeled_vehicle_ptrain/PitmanArm.json", "fmi/wheeled_vehicle_ptrain/Vehicle.json"),
];

const STEERING_ROWS_2: &[(&str, &str, &str, &str)] = &[
        ("veh_steering", "file", "gator/json/Gator_RackPinion.json", "gator/json/Gator_Vehicle.json"),
        ("veh_steering", "file", "gclass/steering/G500_RotaryArm.json", "gclass/vehicle/G500_Vehicle.json"),
        ("veh_steering", "file", "generic/steering/PitmanArm.json", "generic/vehicle/Vehicle_DoubleWishbones.json"),
        ("veh_steering", "file", "hmmwv/steering/HMMWV_RackPinion.json", "hmmwv/vehicle/HMMWV_Vehicle.json"),
        ("veh_steering", "file", "mtv/steering/FMTV_RotaryArm.json", "mtv/vehicle/MTV_Vehicle_WalkingBeam.json"),
        ("veh_steering", "file", "sedan/steering/Sedan_RackPinion.json", "sedan/vehicle/Sedan_Vehicle.json"),
        ("veh_steering", "file", "uaz/steering/UAZ469_RotaryArm.json", "uaz/vehicle/UAZ469_Vehicle.json"),
        ("veh_steering", "file", "uaz/steering/UAZBUS_RotaryArm.json", "uaz/vehicle/UAZBUS_SAEVehicle.json"),
];

#[test]
fn steering_files_set_the_full_lock_angle_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_steering file", STEERING_ROWS_1, home_label, steering_row);
}

#[test]
fn steering_files_set_the_full_lock_angle_part_2() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_steering file", STEERING_ROWS_2, home_label, steering_row);
}


// Steering/axle pairings isolated from the main sweep because they fail with their own deviation (both are
// findings of the model, the assertion is the one of the sweep: the angle at input 0.5 is 0.5 of the angle at 1):
//  * truck rotary arm: the front axle of the truck vehicle is the steerable solid bellcrank axle, but the front
//    wheels turn only 0.12 rad (7 deg) at full lock against the 0.855 rad (49 deg) of the file, and the angle at
//    input 0.5 is 0.76 of it (the MAN solid-bellcrank axles with the same linkage type reach 0.49 to 0.68 rad);
//  * generic rack and pinion on the generic solid axles (its shipped pairing): 0.013 rad, ratio 0.43.
// None of them is changed by running the vehicle in free fall.
// `citybus/steering/CityBus_RackPinion.json` is not used by the CityBus vehicle file (its leaf-spring toe-bar axle is
// steered by the rotary arm), so it is tested on the sedan, whose front axle is steered by a rack and pinion. The
// rack travel at full input is pinion radius x maximum pinion angle: -0.03 m x 15.5 deg for the CityBus file against
// +0.3 m x 15.5 deg for the sedan's own file. The CityBus radius is negative (a rack on the other side of the axle),
// so on the sedan the wheels turn the other way, with a tenth of the rack travel.

#[test]
fn steering_file_citybus_rack_pinion_turns_the_front_wheels() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let home = "sedan/vehicle/Sedan_Vehicle.json";
    let (kind, key, city) = ("veh_steering", "file", "citybus/steering/CityBus_RackPinion.json");
    let own = "sedan/steering/Sedan_RackPinion.json";
    let travel = |file: &str| {
        let j = load(file);
        num(&j, "/Pinion/Radius") * num(&j, "/Pinion/Maximum Angle (deg)").to_radians()
    };
    let (half, full, tag) = steer_angles(&(kind, key, city, home));
    let (half_own, full_own, _) = steer_angles(&(kind, key, own, home));
    let scale = travel(city) / travel(own);
    measure(&format!("{tag} rack travel / own rack travel"), scale, -0.1);
    measure(&format!("{tag} angle / own angle at half input"), full / half_own, 2.0 * scale);
    measure(&format!("{tag} angle / own angle at full input"), full / full_own, scale);
    assert!(full < 0.0, "{tag}: the negative pinion radius must turn the wheels the other way, got {full} rad");
    assert_rel_close(half / full, 0.5, 0.02, &format!("{tag}: angle at input 0.5 over angle at input 1"));
    // Same linkage, a tenth of the rack travel: the angle is a fifth of the own-file angle at half input, less the
    // curvature of the linkage between 8 mm and 41 mm of rack travel (-1.1 % observed, 4.6 % against the full
    // travel); 3 %.
    assert_rel_close(full / half_own, 2.0 * scale, 0.03, &format!("{tag}: steer angle vs the sedan file scaled by the rack travel"));
}

#[test]
fn steering_file_truck_rotary_arm_turns_the_front_wheels() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    steering_row(&("veh_steering", "file", "truck/json/truck_RotaryArm.json", "truck/json/truck_Vehicle.json"));
}

#[test]
fn steering_file_generic_rack_pinion_on_solid_axles_turns_the_front_wheels() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    steering_row(&("veh_steering", "file", "generic/steering/RackPinion.json", "generic/vehicle/Vehicle_SolidAxles.json"));
}
