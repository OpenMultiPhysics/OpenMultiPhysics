//! Static weight balance (ΣF_z = m·g within 0.7 %) and level attitude for every predefined wheeled
//! vehicle template in `omp::vehicle::WHEELED_MODELS` and every steering template in
//! `omp::vehicle::STEERINGS`, plus an `OMP_SKIP_SLOW`-gated 0.1 s load-and-settle sweep over
//! Chrono::Vehicle JSON part files.
//!
//! Reference:
//! * Static vertical equilibrium of a vehicle at rest on flat rigid ground:
//!     Σ_i F_{z,i} = m_total · g   (g = 9.81 m/s²),   v_z → 0,   roll ≈ 0,   pitch ≈ 0.
//! * Curb masses `m_total` [kg] for each predefined Chrono::Vehicle model with `TMeasy` tires are
//!   the sum of chassis, suspension, steering, wheel, and tire masses defined in Chrono's
//!   `chrono_models/vehicle` subsystem sources.
//! * Tolerance: 0.7 % on ΣF_z vs m·g (accounts for residual < 10 mm/s suspension oscillation at
//!   t = 2.0 s), 0.03 rad (1.7°) on |roll| and 0.05 rad (2.9°) on |pitch| (accommodates minor
//!   static suspension rake in asymmetric truck models).

use crate::common::*;
use omp::model::SteppingMode;
use omp::vehicle::{STEERINGS, WHEELED_MODELS};
use std::path::PathBuf;

const G: f64 = 9.81;

/// Predefined wheeled models with appropriate initial drop height `z0` [m], step size `dt` [s],
/// and Chrono curb mass `m_curb` [kg] (TMeasy tires).
const MODEL_SPECS: &[(&str, f64, f64, f64)] = &[
    ("HMMWV (full)", 0.65, 2e-3, 2577.3),
    ("HMMWV (reduced)", 0.65, 2e-3, 2491.4),
    ("Sedan", 0.35, 2e-3, 1678.3),
    ("UAZ bus", 0.50, 2e-3, 2857.9),
    ("Gator utility vehicle", 0.40, 1e-3, 903.9),
    ("City bus", 0.20, 1e-3, 14963.2),
    ("MAN 5t truck", 0.70, 2e-3, 9610.8),
    ("MAN 7t truck", 0.70, 2e-3, 12007.1),
    ("MAN 10t truck", 0.70, 2e-3, 15809.3),
    ("FEDA", 0.65, 2e-3, 6376.5),
    ("Jeep Cherokee", 0.50, 2e-3, 2061.7),
    ("BMW E90", 0.35, 2e-3, 1910.6),
    ("ARTcar (1:10 RC car)", 0.15, 2e-3, 6.84),
    // Exact Chrono Duro mass (TMeasy): 5526.025 kg subsystems + 90.0 kg roll-stabilizer linkage in Duro_Vehicle.cpp.
    ("Duro", 0.45, 1e-3, 5616.0),
    ("Mercedes G500", 0.55, 2e-3, 2930.8),
    ("Unimog U401", 0.55, 1e-3, 3141.4),
    ("MTV truck", 0.75, 2e-3, 10536.9),
    ("LMTV truck", 0.75, 2e-3, 7954.6),
    ("M-Role (full)", 0.80, 2e-3, 36858.1),
];

fn parked_vehicle(model: &str, steering: &str, z0: f64, dt: f64, t_end: f64, steer_cmd: f64) -> Project {
    let mut bld = B::new(&format!("settle_{model}"), "");
    let v = bld.add(
        "vehicle_wheeled",
        "Veh",
        300.0,
        100.0,
        &[
            ("model", ch(model)),
            ("tire", ch("TMeasy")),
            ("steering", ch(steering)),
            ("brake", ch("Simple")),
            ("init_pos", v3(0.0, 0.0, z0)),
            ("init_speed", n(0.0)),
        ],
    );
    let t = bld.add("vehicle_terrain", "Road", 100.0, 250.0, &[("type", ch("Flat rigid"))]);
    // Ramp non-zero steering smoothly over 0.5 s so shaft-based steering motors (ChPitmanArmShafts,
    // 780 deg steering wheel / 26:1 gear ratio) receive a finite setpoint velocity instead of being
    // limited to Baumgarte position-stabilization recovery speed from a t = 0 discontinuity.
    let steer_fn = if steer_cmd.abs() > 0.0 {
        FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, steer_cmd], [t_end.max(0.5), steer_cmd]] }
    } else {
        FnSpec::Const { v: 0.0 }
    };
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[
            ("type", ch("Open-loop inputs")),
            ("throttle", f(FnSpec::Const { v: 0.0 })),
            ("steering", f(steer_fn)),
            ("braking", f(FnSpec::Const { v: 1.0 })),
        ],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = 0.05;
    p.study.solver_qr = true;
    p
}

#[test]
fn every_wheeled_model_settles_to_its_weight_and_level_attitude() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    // Ensure our table covers every single predefined wheeled model in WHEELED_MODELS.
    assert_eq!(MODEL_SPECS.len(), WHEELED_MODELS.len(), "MODEL_SPECS must cover all WHEELED_MODELS");
    for &m in WHEELED_MODELS {
        assert!(MODEL_SPECS.iter().any(|s| s.0 == m), "missing model {m} in MODEL_SPECS");
    }

    let mut fails: Vec<String> = vec![];
    for &(model, z0, dt, m_curb) in MODEL_SPECS {
        let r = run(&parked_vehicle(model, "Pitman arm", z0, dt, 2.0, 0.0), 0);
        let from = r.time.iter().position(|&t| t >= 1.7 - 1e-9).unwrap();
        let mean = |comp: &str, name: &str| -> f64 {
            let y = channel(&r, comp, name);
            y[from..].iter().sum::<f64>() / (y.len() - from) as f64
        };
        let fz_sum = mean("Road", "vertical load (sum of tire Fz)");
        let roll = mean("Veh", "roll");
        let pitch = mean("Veh", "pitch");
        let vz = mean("Veh", "velocity z");
        let w_ref = m_curb * G;

        if !fz_sum.is_finite() || !roll.is_finite() || !pitch.is_finite() {
            fails.push(format!("{model}: non-finite settled state (Fz={fz_sum}, roll={roll}, pitch={pitch})"));
            continue;
        }
        if rel(fz_sum, w_ref) > 0.007 {
            fails.push(format!(
                "{model}: ΣF_z = {fz_sum:.1} N (m={:.1} kg) vs m·g = {w_ref:.1} N (m_ref={m_curb:.1} kg), rel={:.2}%",
                fz_sum / G,
                100.0 * rel(fz_sum, w_ref)
            ));
        }
        if roll.abs() > 0.03 {
            fails.push(format!("{model}: |roll| = {:.4} rad > 0.03 rad", roll.abs()));
        }
        if pitch.abs() > 0.05 {
            fails.push(format!("{model}: |pitch| = {:.4} rad > 0.05 rad", pitch.abs()));
        }
        if vz.abs() > 0.05 {
            fails.push(format!("{model}: residual |v_z| = {:.4} m/s > 0.05 m/s", vz.abs()));
        }
    }
    assert!(fails.is_empty(), "wheeled model settling failures:\n{}", fails.join("\n"));
}

#[test]
fn all_steering_types_settle_to_weight_and_turn_front_wheels() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let w_hmmwv = 2577.3 * G;
    for &steering in STEERINGS {
        // 1. Straight parked settling check (ΣF_z = m·g within 0.7 %, level attitude).
        let r0 = run(&parked_vehicle("HMMWV (full)", steering, 0.65, 2e-3, 1.5, 0.0), 0);
        let from = r0.time.iter().position(|&t| t >= 1.2 - 1e-9).unwrap();
        let fz_ch = channel(&r0, "Road", "vertical load (sum of tire Fz)");
        let fz_mean = fz_ch[from..].iter().sum::<f64>() / (fz_ch.len() - from) as f64;
        let roll = last(&r0, "Veh", "roll");
        let pitch = last(&r0, "Veh", "pitch");
        assert_rel_close(fz_mean, w_hmmwv, 0.007, &format!("steering '{steering}': ΣF_z vs m·g"));
        assert!(roll.abs() < 0.02, "steering '{steering}': roll = {roll} rad");
        assert!(pitch.abs() < 0.02, "steering '{steering}': pitch = {pitch} rad");

        // 2. Positive left steering command turns both front wheels left (steer angle > 0.05 rad).
        let rs = run(&parked_vehicle("HMMWV (full)", steering, 0.65, 2e-3, 1.0, 0.5), 0);
        let st_fl = last(&rs, "Veh", "wheel 1L steer angle");
        let st_fr = last(&rs, "Veh", "wheel 1R steer angle");
        assert!(
            st_fl > 0.05 && st_fr > 0.05,
            "steering '{steering}': expected positive left steer angles, got FL={st_fl:.4}, FR={st_fr:.4} rad"
        );
    }
}

#[test]
fn chrono_vehicle_json_part_files_load_and_settle_sweep() {
    if std::env::var("OMP_SKIP_SLOW").is_ok() {
        return;
    }
    let data_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../chrono/data/vehicle");
    if !data_root.is_dir() {
        return;
    }

    // Representative Chrono::Vehicle JSON wheeled-vehicle definitions paired with matching
    // engine, transmission, and tire part files (0.1 s load-and-settle smoke sweep).
    let suites: &[(&str, &str, &str, &str, f64)] = &[
        (
            "hmmwv/vehicle/HMMWV_Vehicle.json",
            "hmmwv/powertrain/HMMWV_EngineShafts.json",
            "hmmwv/powertrain/HMMWV_AutomaticTransmissionShafts.json",
            "hmmwv/tire/HMMWV_TMeasyTire.json",
            0.65,
        ),
        (
            "hmmwv/vehicle/HMMWV_Vehicle_4WD.json",
            "hmmwv/powertrain/HMMWV_EngineSimpleMap.json",
            "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleMap.json",
            "hmmwv/tire/HMMWV_FialaTire.json",
            0.65,
        ),
        (
            "hmmwv/vehicle/HMMWV_Vehicle_simple.json",
            "hmmwv/powertrain/HMMWV_EngineSimple.json",
            "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleCVT.json",
            "hmmwv/tire/HMMWV_Pac89Tire.json",
            0.65,
        ),
        (
            "hmmwv/vehicle/HMMWV_Vehicle.json",
            "hmmwv/powertrain/HMMWV_EngineSimpleMap.json",
            "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleMap.json",
            "hmmwv/tire/HMMWV_Pac02Tire.json",
            0.65,
        ),
        (
            "hmmwv/vehicle/HMMWV_Vehicle.json",
            "hmmwv/powertrain/HMMWV_EngineSimpleMap.json",
            "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleMap.json",
            "hmmwv/tire/HMMWV_TMsimpleTire.json",
            0.65,
        ),
        (
            "hmmwv/vehicle/HMMWV_Vehicle.json",
            "hmmwv/powertrain/HMMWV_EngineSimpleMap.json",
            "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleMap.json",
            "hmmwv/tire/HMMWV_RigidTire.json",
            0.65,
        ),
        (
            "sedan/vehicle/Sedan_Vehicle.json",
            "sedan/powertrain/Sedan_EngineSimpleMap.json",
            "sedan/powertrain/Sedan_AutomaticTransmissionSimpleMap.json",
            "sedan/tire/Sedan_TMeasyTire.json",
            0.35,
        ),
        (
            "uaz/vehicle/UAZBUS_Vehicle.json",
            "uaz/powertrain/UAZBUS_EngineSimpleMap.json",
            "uaz/powertrain/UAZBUS_AutomaticTransmissionSimpleMap.json",
            "uaz/tire/UAZBUS_TMeasyTireFront.json",
            0.50,
        ),
        (
            "citybus/vehicle/CityBus_Vehicle.json",
            "citybus/powertrain/CityBus_EngineSimpleMap.json",
            "citybus/powertrain/CityBus_AutomaticTransmissionSimpleMap.json",
            "citybus/tire/CityBus_TMeasyTire.json",
            0.20,
        ),
        (
            "MAN/vehicle/MAN_5t_Vehicle_4WD.json",
            "MAN/powertrain/MAN_7t_EngineSimpleMap.json",
            "MAN/powertrain/MAN_7t_AutomaticTransmissionSimpleMap.json",
            "MAN/tire/MAN_TMeasyTire.json",
            0.70,
        ),
        (
            "generic/vehicle/Vehicle_DoubleWishbones.json",
            "generic/powertrain/EngineSimple.json",
            "generic/powertrain/AutomaticTransmissionSimpleMap.json",
            "generic/tire/FialaTire.json",
            0.60,
        ),
        (
            "generic/vehicle/Vehicle_MacPhersonStruts.json",
            "generic/powertrain/EngineSimple.json",
            "generic/powertrain/AutomaticTransmissionSimpleMap.json",
            "generic/tire/FialaTire.json",
            0.60,
        ),
        (
            "generic/vehicle/Vehicle_SolidAxles.json",
            "generic/powertrain/EngineSimple.json",
            "generic/powertrain/AutomaticTransmissionSimpleMap.json",
            "generic/tire/RigidTire.json",
            0.60,
        ),
    ];

    let mut tested = 0usize;
    for &(vf, ef, tf, tirf, z0) in suites {
        let p_vf = data_root.join(vf);
        let p_ef = data_root.join(ef);
        let p_tf = data_root.join(tf);
        let p_tirf = data_root.join(tirf);
        assert!(
            p_vf.is_file() && p_ef.is_file() && p_tf.is_file() && p_tirf.is_file(),
            "missing Chrono JSON part file in suite: ({vf}, {ef}, {tf}, {tirf})"
        );
        let mut bld = B::new("json_part_sweep", "");
        let v = bld.add(
            "vehicle_json",
            "Veh",
            300.0,
            100.0,
            &[
                ("vehicle_file", Value::Text(p_vf.to_string_lossy().to_string())),
                ("engine_file", Value::Text(p_ef.to_string_lossy().to_string())),
                ("trans_file", Value::Text(p_tf.to_string_lossy().to_string())),
                ("tire_file", Value::Text(p_tirf.to_string_lossy().to_string())),
                ("init_pos", v3(0.0, 0.0, z0)),
                ("init_speed", n(0.0)),
            ],
        );
        let t = bld.add("vehicle_terrain", "Road", 100.0, 250.0, &[("type", ch("Flat rigid"))]);
        let d = bld.add(
            "vehicle_driver",
            "Driver",
            500.0,
            250.0,
            &[("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Const { v: 1.0 }))],
        );
        bld.con(t, "vehicle", v, "systems");
        bld.con(d, "vehicle", v, "systems");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.1;
        p.study.dt = 2e-3;
        p.study.out_dt = 0.05;
        p.study.solver_qr = true;

        let r = run(&p, 0);
        let z = last(&r, "Veh", "position z");
        let roll = last(&r, "Veh", "roll");
        assert!(z.is_finite() && z > -0.5 && z < 2.0, "{vf} + {tirf}: bad settled z = {z}");
        assert!(roll.is_finite() && roll.abs() < 0.25, "{vf} + {tirf}: bad roll = {roll}");
        tested += 1;
    }
    assert!(tested >= 8, "expected >= 8 Chrono JSON vehicle part suites to exist and run, ran {tested}");
}
