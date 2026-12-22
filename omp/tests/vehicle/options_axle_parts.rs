//! Brake, wheel and suspension templates of an assembled vehicle: every file of the `veh_axle` options `brake`, `wheel`
//! and `suspension` is built into the HMMWV rig (see `options_rig.rs`) and the airborne front wheels are braked.
//!
//! Reference. A vehicle in free fall (no ground contact, no tire force) with wheels spinning at about 38 rad/s, brake
//! pedal raised from 0 to b between 0.15 s and 0.25 s. The front axle is undriven, so the spindle assembly (spindle
//! body, axle shaft, wheel, tire) turns freely about its axis and the angular momentum balance gives
//!     I_tot dω/dt = -b T_max,   I_tot = I_spindle,yy + I_axle + I_wheel,yy + I_tire,yy,
//! where T_max is the "Maximum Torque" of the brake file and the inertias are those of the suspension, wheel and tire
//! files (a wheel and a tire add their mass and inertia to the spindle body). The pedal b = min(25 I_tot / T_max, 0.9)
//! makes the deceleration about 25 rad/s^2 for every file. The measured torque of the wheel channel is b T_max (the
//! brake templates scale their maximum torque with the pedal). Tolerances, from the deviations observed over all rows
//! (see `check_spin` in `options_rig.rs`): 1e-9 relative on the torque (round-off only, 1.4e-15 observed) and 5e-7 on
//! the deceleration (least-squares slope over 0.30-0.65 s; 1.5e-7 observed at most).
//!
//! Suspension files: the front wheel as built sits at the suspension location plus the design position of the spindle
//! (x = x_loc + Spindle.COM[0], |y| = |Spindle.COM[1]|), to 10 micrometres (the position is built from the file in
//! double precision: the deviation observed is exactly 0 for all rows). The steering mechanism is left out because
//! the tie-rod points of another vehicle do not match the HMMWV steering linkage. A suspension that attaches bodies of
//! its own to the steering mechanism ("Body": "Steering" in a generic suspension file) keeps the HMMWV mechanism,
//! because the template does not tolerate a missing steering subsystem. Solid-axle files without a "Trackbar" block
//! cannot be built by Chrono and are not offered (see `options_tire.rs`).

use super::options_rig::*;
use crate::common::*;

/// One option of a `veh_axle` attribute (brake, wheel or suspension) on the HMMWV rig.
fn axle_row(row: &(&str, &str, &str)) {
    let &(kind, key, opt) = row;
    let mut rig = Rig::hmmwv();
    if key == "suspension" && !refers_to_steering(opt) {
        rig.unsteer();
    }
    rig.set(kind, key, opt);
    let s = spin_down(&rig);
    let tag = format!("{key}:{opt}");
    check_spin(&tag, &s);
    if key == "suspension" {
        let j = load(opt);
        let ex = rig.axles[0].loc[0] + num(&j, "/Spindle/COM/0");
        let ey = num(&j, "/Spindle/COM/1").abs();
        measure(&format!("{tag} spindle x"), s.x, ex);
        measure(&format!("{tag} spindle |y|"), s.y.abs(), ey);
        assert!((s.x - ex).abs() < 1e-5, "{tag}: spindle x = {} m, expected {ex} m", s.x);
        assert!((s.y.abs() - ey).abs() < 1e-5, "{tag}: spindle |y| = {} m, expected {ey} m", s.y.abs());
    }
}

/// True when a joint of a suspension file names the steering mechanism as one of its bodies.
fn refers_to_steering(file: &str) -> bool {
    fn walk(j: &serde_json::Value) -> bool {
        match j {
            serde_json::Value::String(s) => s == "Steering",
            serde_json::Value::Array(a) => a.iter().any(walk),
            serde_json::Value::Object(o) => o.values().any(walk),
            _ => false,
        }
    }
    walk(&load(file))
}

fn row_label(row: &(&str, &str, &str)) -> String {
    format!("{} / {}: {}", row.0, row.1, row.2)
}

const BRAKE_ROWS_1: &[(&str, &str, &str)] = &[
        ("veh_axle", "brake", "MAN/brake/MAN_5t_BrakeShafts.json"),
        ("veh_axle", "brake", "MAN/brake/MAN_5t_BrakeSimple.json"),
        ("veh_axle", "brake", "Nissan_Patrol/json/suv_BrakeSimple_Front.json"),
        ("veh_axle", "brake", "Nissan_Patrol/json/suv_BrakeSimple_Rear.json"),
        ("veh_axle", "brake", "Polaris/Polaris_BrakeShafts.json"),
        ("veh_axle", "brake", "Polaris/Polaris_BrakeSimple.json"),
        ("veh_axle", "brake", "VW_microbus/json/van_BrakeShafts_Front.json"),
        ("veh_axle", "brake", "VW_microbus/json/van_BrakeShafts_Rear.json"),
        ("veh_axle", "brake", "VW_microbus/json/van_BrakeSimple_Front.json"),
        ("veh_axle", "brake", "VW_microbus/json/van_BrakeSimple_Rear.json"),
        ("veh_axle", "brake", "articulated_chassis/ACV_BrakeSimple.json"),
        ("veh_axle", "brake", "audi/json/audi_BrakeShafts.json"),
        ("veh_axle", "brake", "audi/json/audi_BrakeSimple.json"),
        ("veh_axle", "brake", "citybus/brake/CityBus_BrakeShafts.json"),
        ("veh_axle", "brake", "citybus/brake/CityBus_BrakeSimple.json"),
        ("veh_axle", "brake", "duro/brakes/duro_brake_shafts.json"),
        ("veh_axle", "brake", "fmi/wheeled_vehicle/BrakeSimple_Front.json"),
        ("veh_axle", "brake", "fmi/wheeled_vehicle/BrakeSimple_Rear.json"),
        ("veh_axle", "brake", "fmi/wheeled_vehicle_ptrain/BrakeSimple_Front.json"),
];

const BRAKE_ROWS_2: &[(&str, &str, &str)] = &[
        ("veh_axle", "brake", "fmi/wheeled_vehicle_ptrain/BrakeSimple_Rear.json"),
        ("veh_axle", "brake", "gator/json/Gator_BrakeShafts.json"),
        ("veh_axle", "brake", "gclass/brake/G500_BrakeShafts_Front.json"),
        ("veh_axle", "brake", "gclass/brake/G500_BrakeShafts_Rear.json"),
        ("veh_axle", "brake", "gclass/brake/G500_BrakeSimple_Front.json"),
        ("veh_axle", "brake", "gclass/brake/G500_BrakeSimple_Rear.json"),
        ("veh_axle", "brake", "generic/brake/BrakeShafts.json"),
        ("veh_axle", "brake", "generic/brake/BrakeSimple.json"),
        ("veh_axle", "brake", "hmmwv/brake/HMMWV_BrakeShafts_Front.json"),
        ("veh_axle", "brake", "hmmwv/brake/HMMWV_BrakeShafts_Rear.json"),
        ("veh_axle", "brake", "mtv/brake/FMTV_BrakeShafts.json"),
        ("veh_axle", "brake", "sedan/brake/Sedan_BrakeShafts.json"),
        ("veh_axle", "brake", "sedan/brake/Sedan_BrakeSimple.json"),
        ("veh_axle", "brake", "truck/json/truck_BrakeSimple.json"),
        ("veh_axle", "brake", "uaz/brake/UAZBUS_BrakeShafts_Front.json"),
        ("veh_axle", "brake", "uaz/brake/UAZBUS_BrakeShafts_Rear.json"),
        ("veh_axle", "brake", "uaz/brake/UAZBUS_BrakeSimple_Front.json"),
        ("veh_axle", "brake", "uaz/brake/UAZBUS_BrakeSimple_Rear.json"),
];

#[test]
fn brake_files_set_the_front_brake_torque_and_spin_down_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_axle brake files", BRAKE_ROWS_1, row_label, axle_row);
}

#[test]
fn brake_files_set_the_front_brake_torque_and_spin_down_part_2() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_axle brake files", BRAKE_ROWS_2, row_label, axle_row);
}

const WHEEL_ROWS_1: &[(&str, &str, &str)] = &[
        ("veh_axle", "wheel", "MAN/wheel/MAN_5t_Wheel.json"),
        ("veh_axle", "wheel", "Nissan_Patrol/json/suv_Wheel.json"),
        ("veh_axle", "wheel", "Polaris/Polaris_Wheel.json"),
        ("veh_axle", "wheel", "VW_microbus/json/van_Wheel.json"),
        ("veh_axle", "wheel", "articulated_chassis/ACV_Wheel.json"),
        ("veh_axle", "wheel", "audi/json/audi_Wheel.json"),
        ("veh_axle", "wheel", "citybus/wheel/CityBus_Wheel.json"),
        ("veh_axle", "wheel", "duro/wheels/duro_wheel.json"),
        ("veh_axle", "wheel", "fmi/wheeled_vehicle/Wheel.json"),
        ("veh_axle", "wheel", "fmi/wheeled_vehicle_ptrain/Wheel.json"),
        ("veh_axle", "wheel", "gator/json/Gator_Wheel.json"),
        ("veh_axle", "wheel", "gclass/wheel/G500_Wheel.json"),
        ("veh_axle", "wheel", "generic/wheel/WheelSimple.json"),
        ("veh_axle", "wheel", "mtv/wheel/FMTV_Wheel.json"),
        ("veh_axle", "wheel", "sedan/wheel/Sedan_Wheel.json"),
        ("veh_axle", "wheel", "truck/json/truck_Wheel.json"),
        ("veh_axle", "wheel", "uaz/wheel/UAZBUS_Wheel.json"),
        ("veh_axle", "wheel", "ultra_tow/UT_Wheel.json"),
];

#[test]
fn wheel_files_set_the_front_spin_down_inertia_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_axle wheel files", WHEEL_ROWS_1, row_label, axle_row);
}

const SUSP_ROWS_1: &[(&str, &str, &str)] = &[
        ("veh_axle", "suspension", "MAN/suspension/MAN_10t_Front1SolidThreeLinkAxle.json"),
        ("veh_axle", "suspension", "MAN/suspension/MAN_10t_Front2SolidThreeLinkAxle.json"),
        ("veh_axle", "suspension", "MAN/suspension/MAN_5t_FrontSolidThreeLinkAxle.json"),
        ("veh_axle", "suspension", "MAN/suspension/MAN_5t_RearSolidThreeLinkAxle.json"),
        ("veh_axle", "suspension", "MAN/suspension/MAN_7t_RearSolidThreeLinkAxle.json"),
        ("veh_axle", "suspension", "Nissan_Patrol/json/suv_DoubleWishboneFront.json"),
        ("veh_axle", "suspension", "Nissan_Patrol/json/suv_DoubleWishboneRear.json"),
        ("veh_axle", "suspension", "Polaris/Polaris_Front_DoubleWishbone.json"),
        ("veh_axle", "suspension", "Polaris/Polaris_Rear_TrailingArm.json"),
        ("veh_axle", "suspension", "VW_microbus/json/van_DoubleWishboneFront.json"),
        ("veh_axle", "suspension", "VW_microbus/json/van_SemiTrailingArm.json"),
        ("veh_axle", "suspension", "articulated_chassis/ACV_RigidSuspension.json"),
        ("veh_axle", "suspension", "audi/json/audi_DoubleWishbone.json"),
        ("veh_axle", "suspension", "audi/json/audi_MultiLink.json"),
        ("veh_axle", "suspension", "citybus/suspension/CityBus_LeafspringAxle.json"),
];

const SUSP_ROWS_2: &[(&str, &str, &str)] = &[
        ("veh_axle", "suspension", "citybus/suspension/CityBus_ToeLeafspringAxle.json"),
        ("veh_axle", "suspension", "duro/suspension/duro_dedion_axle.json"),
        ("veh_axle", "suspension", "duro/suspension/duro_toebar_dedion.json"),
        ("veh_axle", "suspension", "fmi/wheeled_vehicle/DoubleWishboneFront.json"),
        ("veh_axle", "suspension", "fmi/wheeled_vehicle/DoubleWishboneRear.json"),
        ("veh_axle", "suspension", "fmi/wheeled_vehicle_ptrain/DoubleWishboneFront.json"),
        ("veh_axle", "suspension", "fmi/wheeled_vehicle_ptrain/DoubleWishboneRear.json"),
        ("veh_axle", "suspension", "gator/json/Gator_RigidSuspensionRear.json"),
        ("veh_axle", "suspension", "gator/json/Gator_SingleWishboneFront.json"),
        ("veh_axle", "suspension", "gclass/suspension/G500_FrontAxle.json"),
        ("veh_axle", "suspension", "gclass/suspension/G500_RearAxle.json"),
        ("veh_axle", "suspension", "generic/suspension/DeDionAxle.json"),
        ("veh_axle", "suspension", "generic/suspension/DoubleWishbone.json"),
        ("veh_axle", "suspension", "generic/suspension/DoubleWishboneCurve.json"),
        ("veh_axle", "suspension", "generic/suspension/HendricksonPRIMAXX.json"),
        ("veh_axle", "suspension", "generic/suspension/MacPhersonStrut.json"),
        ("veh_axle", "suspension", "generic/suspension/MultiLink.json"),
];

const SUSP_ROWS_3: &[(&str, &str, &str)] = &[
        ("veh_axle", "suspension", "generic/suspension/RigidPinnedAxle.json"),
        ("veh_axle", "suspension", "generic/suspension/RigidSuspension.json"),
        ("veh_axle", "suspension", "generic/suspension/SemiTrailingArm.json"),
        ("veh_axle", "suspension", "generic/suspension/SolidAxle.json"),
        ("veh_axle", "suspension", "generic/suspension/ThreeLinkIRS.json"),
        ("veh_axle", "suspension", "generic/suspension/ToeBarDeDionAxle.json"),
        ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneFront_bushings.json"),
        ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneFront_mapShock.json"),
        ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneFront_replica.json"),
        ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneRear_bushings.json"),
        ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneRear_mapShock.json"),
        ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneReducedFront.json"),
        ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneReducedRear.json"),
        ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_ThreeLinkIRS.json"),
        ("veh_axle", "suspension", "mtv/suspension/FMTV_ToeBarLeafSpringAxle.json"),
        ("veh_axle", "suspension", "mtv/suspension/MTV_SolidThreeLinkAxleF.json"),
        ("veh_axle", "suspension", "mtv/suspension/MTV_SolidThreeLinkAxleR.json"),
];

const SUSP_ROWS_4: &[(&str, &str, &str)] = &[
        ("veh_axle", "suspension", "sedan/suspension/Sedan_DoubleWishbone.json"),
        ("veh_axle", "suspension", "sedan/suspension/Sedan_MultiLink.json"),
        ("veh_axle", "suspension", "truck/json/truck_FrontSolidThreeLinkAxle.json"),
        ("veh_axle", "suspension", "truck/json/truck_RearSolidThreeLinkAxle.json"),
        ("veh_axle", "suspension", "uaz/suspension/UAZ469_FrontLeafspringAxle.json"),
        ("veh_axle", "suspension", "uaz/suspension/UAZBUS_FrontLeafspringAxle.json"),
        ("veh_axle", "suspension", "uaz/suspension/UAZBUS_FrontPushPipeAxle.json"),
        ("veh_axle", "suspension", "uaz/suspension/UAZBUS_FrontSAELeafspringAxle.json"),
        ("veh_axle", "suspension", "uaz/suspension/UAZBUS_FrontSAELeafspringAxle_replica.json"),
        ("veh_axle", "suspension", "uaz/suspension/UAZBUS_RearLeafspringAxle.json"),
        ("veh_axle", "suspension", "uaz/suspension/UAZBUS_RearPushPipeAxle.json"),
        ("veh_axle", "suspension", "uaz/suspension/UAZBUS_RearSAELeafspringAxle.json"),
        ("veh_axle", "suspension", "ultra_tow/UT_LeafspringAxle.json"),
        ("veh_axle", "suspension", "utv_trailer/UTV_LeafspringAxle.json"),
];

#[test]
fn suspension_files_set_the_spindle_position_and_spin_down_inertia_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_axle suspension files", SUSP_ROWS_1, row_label, axle_row);
}

#[test]
fn suspension_files_set_the_spindle_position_and_spin_down_inertia_part_2() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_axle suspension files", SUSP_ROWS_2, row_label, axle_row);
}

#[test]
fn suspension_files_set_the_spindle_position_and_spin_down_inertia_part_3() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_axle suspension files", SUSP_ROWS_3, row_label, axle_row);
}

#[test]
fn suspension_files_set_the_spindle_position_and_spin_down_inertia_part_4() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_axle suspension files", SUSP_ROWS_4, row_label, axle_row);
}

