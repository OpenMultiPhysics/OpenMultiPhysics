//! CAD parts of the examples, imported from STEP files.
//!
//! `parts/<name>.step` is what an example imports, the same way as a STEP file is imported in the Geometry workspace:
//! the body becomes the geometry of a component and stays linked to its CAD design. `parts/<name>.json` is the
//! SolidCraft command script from which `scripts/make_parts.sh` makes the STEP file. Lengths in both are in
//! millimeters. A part is drawn in the frame of the component that uses it.

use omp_core::builder::B;
use omp_core::geom::eval::materialize_import_file;
use omp_core::geom::solidcraft_bridge::body_to_geometry_asset;
use omp_core::geom::{CadDocument, CadSourceRef, CadSourceTarget, GeometryAsset, ImportSource};
use solidcraft_embed::SolidCraftHost;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

macro_rules! step_files {
    ($($name:literal),* $(,)?) => {
        /// The STEP files by part name.
        const FILES: &[(&str, &[u8])] =
            &[$(($name, include_bytes!(concat!("../parts/", $name, ".step")).as_slice())),*];
    };
}

step_files![
    "anchor_post",
    "arm_link_250",
    "arm_link_350",
    "arm_link_400",
    "arm_link_400y",
    "arm_link_500",
    "arm_link_500y",
    "arm_link_down_400",
    "arm_link_down_500",
    "bearing_pedestals",
    "bevel_gear_case",
    "bioreactor_headplate",
    "blade_hub",
    "car_sedan",
    "cargo_crate",
    "cart_carriage",
    "cell_row_holder",
    "chiller_skid",
    "clamp_stand",
    "cobot_forearm_400",
    "cobot_turret",
    "cobot_upper_450",
    "cobot_upper_500",
    "connecting_rod",
    "connecting_rod_145",
    "cradle_stand",
    "crane_boom",
    "crush_anvil_fixture",
    "dc_motor_frame",
    "delta_platform",
    "drive_arm",
    "drive_flywheel",
    "drone_airframe",
    "engine_block_half",
    "eye_rod",
    "fatigue_grip",
    "feeder_base",
    "finger_distal",
    "finger_proximal",
    "fowt_rotor",
    "gripper_body",
    "gripper_finger",
    "hand_palm",
    "hardening_fixture",
    "hoist_drum",
    "hoist_machine",
    "humanoid_shank",
    "humanoid_thigh",
    "induction_coil_4turn",
    "joint_drum_r100",
    "joint_eye_link_600",
    "joint_flange_nut",
    "joint_fork_link_500",
    "joint_lead_screw",
    "joint_motion_table",
    "joint_pin_stand_1200",
    "joint_pin_stand_750",
    "joint_sensor_mast",
    "joint_sheave_r80",
    "joint_weight_100",
    "joint_weight_130",
    "linear_carriage",
    "loader_lift_arms",
    "loader_wheel",
    "m20_bolt",
    "m20_nut",
    "mast_segment",
    "mecanum_hub",
    "pendulum_rod",
    "phone_frame",
    "pot_magnet",
    "quad_hip",
    "quad_shank",
    "quad_shank_220",
    "quad_thigh",
    "quad_thigh_220",
    "quad_torso",
    "quadrotor",
    "reducer_casing",
    "resistor_clamp_stand",
    "ring_stand_funnel",
    "robot_pedestal",
    "rocket_engine",
    "rod_chuck",
    "rotary_engine_housing",
    "scara_link_225",
    "scara_link_250",
    "slew_hub",
    "speaker_cabinet",
    "speaker_cone",
    "thrust_stand_nacelle",
    "tip_mass_socket",
    "top_rotor",
    "traffic_cone",
    "tube_link_160",
    "tube_link_180",
    "tube_link_320",
    "tube_link_340",
    "turbojet_casing",
    "tvc_engine",
    "volute_casing",
    "washer_drum",
    "web_flywheel",
    "wheel_and_tyre",
];

/// A part as it was read from its STEP file.
struct Part {
    asset: GeometryAsset,
    design_json: String,
    target: CadSourceTarget,
}

fn read(name: &str) -> Result<Part, String> {
    let bytes = FILES.iter().find(|(n, _)| *n == name).ok_or("there is no such part")?.1;
    let path = materialize_import_file(&ImportSource::from_embedded(format!("{name}.step"), bytes))?;
    let mut host = SolidCraftHost::new(name);
    host.import_step(&path)?;
    let bodies = host.bodies_si();
    let [body] = bodies.as_slice() else {
        return Err(format!("the file has {} bodies instead of one", bodies.len()));
    };
    let mut asset = body_to_geometry_asset(body, None);
    asset.name = name.into();
    // examples define the interfaces that they use
    asset.interfaces.clear();
    let target = CadSourceTarget::Body { name: body.name.clone(), occurrence_id: body.occurrence_id };
    // without the link to the temporary file from which the part was read
    let mut design: serde_json::Value = serde_json::from_str(&host.to_design_json()?).map_err(|e| e.to_string())?;
    design.as_object_mut().ok_or("the design is not an object")?.remove("links");
    Ok(Part { asset, design_json: design.to_string(), target })
}

fn part(name: &str) -> Result<Arc<Part>, String> {
    static PARTS: OnceLock<RwLock<HashMap<String, Arc<Part>>>> = OnceLock::new();
    static IMPORT_LOCK: Mutex<()> = Mutex::new(());
    let map = PARTS.get_or_init(Default::default);
    if let Some(p) = map.read().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Ok(p.clone());
    }
    let _import_guard = IMPORT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = map.read().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Ok(p.clone());
    }
    let made = Arc::new(read(name).map_err(|e| format!("CAD part '{name}': {e}"))?);
    map.write().unwrap_or_else(|e| e.into_inner()).insert(name.into(), made.clone());
    Ok(made)
}

/// Makes the STEP part `name` the geometry of component `comp`, linked to its CAD design. Returns the geometry ID.
/// A geometry that several components share is imported once: bind it to the others with [`B::bind_geom`].
///
/// # Panics
/// If the part can't be read, which is a mistake in the example library.
pub fn import_step(b: &mut B, comp: u32, name: &str) -> u32 {
    let part = part(name).unwrap_or_else(|e| panic!("{e}"));
    let material = b.p.comp(comp).and_then(|c| c.material.clone());
    let doc = CadDocument {
        name: name.into(),
        design_json: part.design_json.clone(),
        default_material_id: material,
        ..Default::default()
    };
    let doc_id = b.p.add_cad_document(doc);
    let mut asset = part.asset.clone();
    asset.cad_source = Some(CadSourceRef { doc_id, target: part.target.clone() });
    b.set_geom(comp, asset)
}

/// Imports part `name` as the geometry of `comp` the first time and binds later components to the same geometry.
pub fn shared_part(b: &mut B, comp: u32, name: &str, geom: &mut Option<u32>) {
    match *geom {
        Some(g) => b.bind_geom(comp, g),
        None => *geom = Some(import_step(b, comp, name)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every file in `parts/` is in the list, and every part reads as one body.
    #[test]
    fn every_part_is_listed_and_reads_as_one_body() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/parts");
        let mut on_disk: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.unwrap().file_name().to_str()?.strip_suffix(".json").map(str::to_owned))
            .collect();
        on_disk.sort();
        let mut listed: Vec<&str> = FILES.iter().map(|(name, _)| *name).collect();
        listed.sort_unstable();
        assert_eq!(on_disk, listed);
        for name in listed {
            part(name).unwrap_or_else(|e| panic!("{e}"));
        }
    }
}
