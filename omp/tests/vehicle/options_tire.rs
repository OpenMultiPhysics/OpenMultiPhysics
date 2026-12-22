//! Tire templates of an assembled vehicle: every file of the `veh_tire` option `file` is built into the HMMWV rig (see
//! `options_rig.rs`).
//!
//! Rigid-body tire models (rigid, TMeasy, TMsimple, Fiala, Pac89, Pac02): the front wheel as built has the
//! unloaded radius and the width of the tire file (the `Design`, `Dimension` or `DIMENSION` block, or the tire property
//! file named by the template), to 1 micrometre (the size is built from the file in double precision: the deviation
//! observed is exactly 0 for all rows), and the airborne front wheel brakes with I_tot dω/dt = -b T_max where the tire
//! inertia I_tire,yy of the file is part of I_tot (a tire adds its mass and inertia to the spindle body; see
//! `options_axle_parts.rs` for the balance and the tolerances).
//!
//! Deformable tires (ANCF, Reissner shell, solid FE): no inertia entry and a mesh with thousands of nodes. The first
//! few 0.5 ms steps of the vehicle are run and the wheels must start spinning at v / R with the tire radius R of the
//! file (Chrono gives the tire nodes the velocity of their spinning wheel): 18 m/s over the radius to 1e-6 (the
//! first output sample is the initial state, which the bridge sets from the file radius: 0 deviation observed for
//! all rows that run). The ANCF4 and Reissner tires run with HHT-alpha; the large tires have their own tests below
//! because they are far slower (one run each).
//!
//! Tire files of a template that Chrono has no class for (MFTire, PacejkaTire) are not offered; the test at the end
//! checks that, and the same for the solid-axle suspension files without a trackbar.

use super::options_rig::*;
use crate::common::*;

fn tire_row(row: &(&str, &str, &str)) {
    let &(kind, key, opt) = row;
    let mut rig = Rig::hmmwv();
    rig.set(kind, key, opt);
    let s = spin_down(&rig);
    let tag = format!("tire:{opt}");
    check_spin(&tag, &s);
    match tire_size(opt) {
        Some((r, w)) => {
            measure(&format!("{tag} radius"), s.radius, r);
            measure(&format!("{tag} width"), s.width, w);
            assert!((s.radius - r).abs() < 1e-6, "{tag}: tire radius {} m, file {r} m", s.radius);
            assert!((s.width - w).abs() < 1e-6, "{tag}: tire width {} m, file {w} m", s.width);
        }
        None => panic!("{tag}: no tire size in the file"),
    }
}

fn deformable_row(row: &(&str, &str, &str)) {
    deformable_run(row, Integrator::Hht);
}

fn deformable_run(row: &(&str, &str, &str), integrator: Integrator) {
    let &(kind, key, opt) = row;
    let mut rig = Rig::hmmwv();
    rig.set(kind, key, opt);
    let radius = num(&load(opt), "/Tire Radius");
    let sim = Sim { z0: 4.5, speed: 18.0, dt: 5e-4, t_end: 0.003, out_dt: 5e-4 };
    let mut p = project(&rig, &sim, Drive::coast());
    p.study.integrator = integrator;
    let r = run(&p, 0);
    let w = channel(&r, "Veh", "wheel 1L angular speed");
    let tag = format!("tire:{opt}");
    assert!(w.iter().all(|x| x.is_finite()), "{tag}: wheel speed not finite");
    let v = w[0].abs() * radius;
    measure(&format!("{tag} w R"), v, 18.0);
    assert_rel_close(v, 18.0, 1e-6, &format!("{tag}: wheel speed times tire radius {radius} m vs 18 m/s"));
}

fn row_label(row: &(&str, &str, &str)) -> String {
    format!("{} / {}: {}", row.0, row.1, row.2)
}

const TIRE_ROWS_1: &[(&str, &str, &str)] = &[
        ("veh_tire", "file", "MAN/tire/MAN_RigidMeshTire.json"),
        ("veh_tire", "file", "MAN/tire/MAN_TMeasyTire.json"),
        ("veh_tire", "file", "Nissan_Patrol/json/suv_Pac02Tire.json"),
        ("veh_tire", "file", "Nissan_Patrol/json/suv_Pac89Tire.json"),
        ("veh_tire", "file", "Nissan_Patrol/json/suv_RigidTire.json"),
        ("veh_tire", "file", "Nissan_Patrol/json/suv_TMeasyTire.json"),
        ("veh_tire", "file", "Polaris/Polaris_Pac02Tire.json"),
        ("veh_tire", "file", "Polaris/Polaris_RigidMeshTire.json"),
        ("veh_tire", "file", "Polaris/Polaris_RigidTire.json"),
        ("veh_tire", "file", "Polaris/Polaris_TMeasyTire.json"),
        ("veh_tire", "file", "VW_microbus/json/van_Pac02Tire.json"),
        ("veh_tire", "file", "VW_microbus/json/van_Pac02Tire_extTIR.json"),
        ("veh_tire", "file", "VW_microbus/json/van_TMeasyTire.json"),
        ("veh_tire", "file", "VW_microbus/json/van_TMeasyTireFull.json"),
        ("veh_tire", "file", "VW_microbus/json/van_TMsimpleTire.json"),
        ("veh_tire", "file", "VW_microbus/json/van_TMsimpleTireFull.json"),
];

const TIRE_ROWS_2: &[(&str, &str, &str)] = &[
        ("veh_tire", "file", "articulated_chassis/ACV_RigidTire.json"),
        ("veh_tire", "file", "audi/json/audi_Pac02Tire.json"),
        ("veh_tire", "file", "audi/json/audi_RigidTire.json"),
        ("veh_tire", "file", "audi/json/audi_TMeasyTire.json"),
        ("veh_tire", "file", "citybus/tire/CityBus_Pac02Tire.json"),
        ("veh_tire", "file", "citybus/tire/CityBus_RigidTire.json"),
        ("veh_tire", "file", "citybus/tire/CityBus_TMeasyTire.json"),
        ("veh_tire", "file", "cosim/curiosity/Curiosity_RigidTire_cyl.json"),
        ("veh_tire", "file", "cosim/curiosity/Curiosity_RigidTire_real.json"),
        ("veh_tire", "file", "cosim/tire/RigidTire_mesh_coarse.json"),
        ("veh_tire", "file", "cosim/tire/RigidTire_mesh_fine.json"),
        ("veh_tire", "file", "cosim/viper/Viper_RigidTire_cyl.json"),
        ("veh_tire", "file", "cosim/viper/Viper_RigidTire_real.json"),
        ("veh_tire", "file", "duro/tires/duro_rigid_tire.json"),
        ("veh_tire", "file", "duro/tires/duro_tmeasy_tire.json"),
];

const TIRE_ROWS_3: &[(&str, &str, &str)] = &[
        ("veh_tire", "file", "fmi/handling_tire/TMeasyTire.json"),
        ("veh_tire", "file", "gator/json/Gator_TMeasyTireFront.json"),
        ("veh_tire", "file", "gator/json/Gator_TMeasyTireRear.json"),
        ("veh_tire", "file", "gclass/tire/G500_RigidTire.json"),
        ("veh_tire", "file", "gclass/tire/G500_TMeasyTire.json"),
        ("veh_tire", "file", "generic/tire/FialaTire.json"),
        ("veh_tire", "file", "generic/tire/RigidTire.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_FialaTire.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_Fiala_converted.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_Pac02Tire.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_Pac89Tire.json"),
];

const TIRE_ROWS_4: &[(&str, &str, &str)] = &[
        ("veh_tire", "file", "hmmwv/tire/HMMWV_RigidMeshTire.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_RigidMeshTire_Coarse.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_RigidMeshTire_CoarseClosed.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_RigidTire.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_TMsimpleTire.json"),
        ("veh_tire", "file", "mtv/tire/FMTV_TMeasyTire.json"),
        ("veh_tire", "file", "sedan/tire/Sedan_Pac02Tire.json"),
        ("veh_tire", "file", "sedan/tire/Sedan_RigidTire.json"),
        ("veh_tire", "file", "sedan/tire/Sedan_TMeasyTire.json"),
        ("veh_tire", "file", "truck/json/truck_TMeasyTire.json"),
        ("veh_tire", "file", "uaz/tire/UAZBUS_Pac02Tire.json"),
        ("veh_tire", "file", "uaz/tire/UAZBUS_TMeasyTireFront.json"),
        ("veh_tire", "file", "uaz/tire/UAZBUS_TMeasyTireRear.json"),
        ("veh_tire", "file", "ultra_tow/UT_RigidTire.json"),
        ("veh_tire", "file", "ultra_tow/UT_TMeasyTire.json"),
];

const DEFORMABLE_TIRE_ROWS: &[(&str, &str, &str)] = &[
        ("veh_tire", "file", "Polaris/Polaris_ANCF4Tire_Lumped.json"),
        ("veh_tire", "file", "cosim/tire/ReissnerTire.json"),
        ("veh_tire", "file", "cosim/tire/ReissnerTire_lugs.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_ANCF4Tire.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_ANCF4Tire_Lumped.json"),
        ("veh_tire", "file", "hmmwv/tire/HMMWV_ReissnerTire.json"),
];

#[test]
fn tire_files_set_size_and_spin_down_inertia_part_1() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_tire file (rigid-body tire models)", TIRE_ROWS_1, row_label, tire_row);
}

#[test]
fn tire_files_set_size_and_spin_down_inertia_part_2() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_tire file (rigid-body tire models)", TIRE_ROWS_2, row_label, tire_row);
}

#[test]
fn tire_files_set_size_and_spin_down_inertia_part_3() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_tire file (rigid-body tire models)", TIRE_ROWS_3, row_label, tire_row);
}

#[test]
fn tire_files_set_size_and_spin_down_inertia_part_4() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    sweep("veh_tire file (rigid-body tire models)", TIRE_ROWS_4, row_label, tire_row);
}

#[test]
fn deformable_tire_files_start_spinning_at_v_over_r() {
    if crate::common::skip_if_slow("deformable tires") {
        return;
    }
    sweep("veh_tire file (deformable tires)", DEFORMABLE_TIRE_ROWS, row_label, deformable_row);
}

/// Solid FE tire (about 56 000 unknowns). Run with the default integrator: with HHT-alpha the system is reported
/// singular and refused by the direct solver (sparse QR limit of 6000 unknowns), while the linearized implicit Euler
/// step runs (about 11 s).
#[test]
fn solid_fea_tire_file_starts_spinning_at_v_over_r() {
    if crate::common::skip_if_slow("deformable tires") {
        return;
    }
    deformable_run(&("veh_tire", "file", "hmmwv/tire/HMMWV_SolidFEATire.json"), Integrator::EulerImplicitLinearized);
}

// 8-node ANCF tire models run in their own tests below with linearized implicit Euler due to their mesh size
// (26 000 to 75 000 unknowns).

#[test]
fn polaris_ancf8_lumped_tire_file_starts_spinning_at_v_over_r() {
    if crate::common::skip_if_slow("deformable tires") {
        return;
    }
    deformable_run(&("veh_tire", "file", "Polaris/Polaris_ANCF8Tire_Lumped.json"), Integrator::EulerImplicitLinearized);
}

#[test]
fn hmmwv_ancf8_tire_file_starts_spinning_at_v_over_r() {
    if crate::common::skip_if_slow("deformable tires") {
        return;
    }
    deformable_run(&("veh_tire", "file", "hmmwv/tire/HMMWV_ANCF8Tire.json"), Integrator::EulerImplicitLinearized);
}

#[test]
fn hmmwv_ancf8_lumped_tire_file_starts_spinning_at_v_over_r() {
    if crate::common::skip_if_slow("deformable tires") {
        return;
    }
    deformable_run(&("veh_tire", "file", "hmmwv/tire/HMMWV_ANCF8Tire_Lumped.json"), Integrator::EulerImplicitLinearized);
}

// Files that Chrono cannot build are not offered: `ReadTireJSON` has no class for the "MFTire" (magic-formula
// parameter files) and "PacejkaTire" templates, and the reader of a solid axle needs its "Trackbar" block (the CityBus
// solid-axle files have none). The lists of the options are built from the data directory by the template of the file.

/// Tire templates that `ReadTireJSON` builds (chrono/src/chrono_vehicle/utils/ChVehicleUtilsJSON.cpp).
const TIRE_TEMPLATES: &[&str] = &[
    "RigidTire",
    "TMeasyTire",
    "TMsimpleTire",
    "FialaTire",
    "Pac89Tire",
    "Pac02Tire",
    "ANCFTire",
    "ReissnerTire",
    "SolidFEATire",
];

#[test]
fn offered_tire_and_suspension_files_have_a_template_chrono_builds() {
    let lib = omp::library::library();
    let options = |kind: &str, key: &str| -> Vec<&'static str> {
        lib.iter()
            .find(|d| d.kind == kind)
            .and_then(|d| d.params.iter().find(|p| p.key == key))
            .and_then(|p| p.kind.choice_options())
            .unwrap_or_else(|| panic!("{kind}.{key} is not a dropdown"))
    };
    let tires = options("veh_tire", "file");
    assert!(tires.len() > 20, "only {} tire files offered (data directory not found?)", tires.len());
    for f in &tires {
        let t = load(f)["Template"].as_str().unwrap_or_default().to_string();
        assert!(
            TIRE_TEMPLATES.contains(&t.as_str()),
            "tire file {f} has the template '{t}', which Chrono cannot build"
        );
    }
    for f in [
        "generic/tire/MagicFormula52_Parameters.json",
        "generic/tire/MagicFormula61_Parameters.json",
        "generic/tire/MagicFormula62_Parameters.json",
        "hmmwv/tire/HMMWV_PacejkaTire.json",
    ] {
        assert!(!tires.contains(&f), "{f} (template without a Chrono class) is offered");
    }
    let susp = options("veh_axle", "suspension");
    let mut solid_axles = 0;
    for f in &susp {
        let j = load(f);
        if j["Template"].as_str() == Some("SolidAxle") {
            solid_axles += 1;
            assert!(j.get("Trackbar").is_some_and(|t| t.is_object()), "solid-axle file {f} has no \"Trackbar\" block");
        }
    }
    assert!(solid_axles >= 1, "the generic solid axle is not offered");
    for f in ["citybus/suspension/CityBus_SolidAxleFront.json", "citybus/suspension/CityBus_SolidAxleRear.json"] {
        assert!(!susp.contains(&f), "{f} (solid axle without a trackbar) is offered");
    }
}
