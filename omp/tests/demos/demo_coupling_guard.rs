//! Demo coupling guard: ensures every registered example model has no unexpected disconnected
//! physics groups (separate connected subsystems carrying distinct physics domains).
//!
//! Only explicitly categorized benchmarks, optical/non-contact inspection cells, or multi-lane
//! showcases listed in [`DISCONNECTED_ALLOWLIST`] may contain disconnected cross-domain groups.

use crate::common::*;
use std::collections::HashSet;

/// Explicitly allowed examples with disconnected cross-domain physics groups: `(demo_id, reason)`.
///
/// Categories:
/// 1. Side-by-side multi-lane comparison benchmarks (independent lanes in one project).
/// 2. Optical / non-contact perception cells (camera optically inspects an FE thermal part
///    across an air gap without a physical wire).
/// 3. Multi-lane showcases awaiting future cross-domain coupling extensions.
const DISCONNECTED_ALLOWLIST: &[(&str, &str)] = &[
    // --- Side-by-side multi-lane comparison benchmarks ---
    (
        "housing_fluid_machines",
        "side-by-side benchmark: five independent fluid-machine housing reaction lanes (refrigerant, pump, plunger, cylinder, shaft ROM)",
    ),
    (
        "th_two_identical_units_one_node",
        "side-by-side benchmark: electric-heated resistor node alongside independent convective-plate comparison",
    ),
    // --- Kinematic manufacturing machine scenery around FE process models ---
    (
        "mfg_butt_weld_goldak_thermal",
        "kinematic manufacturing scenery: toggle clamp geometry surrounds the standalone FE weld coupon",
    ),
    (
        "mfg_tjoint_weld_distortion",
        "kinematic manufacturing scenery: weld positioner tilt/faceplate surrounds the standalone T-joint weldment",
    ),
    (
        "mfg_fibre_laser_cutting_distortion",
        "kinematic manufacturing scenery: gantry/enclosure moving scenery surrounds the standalone laser-cut sheet",
    ),
    (
        "mfg_waam_robot_cell_deposition",
        "kinematic manufacturing scenery: articulated robot arm scenery surrounds the standalone WAAM substrate",
    ),
    (
        "mfg_large_format_pellet_extrusion_warp",
        "kinematic manufacturing scenery: gantry printer head scenery surrounds the standalone printed part",
    ),
    // --- Optical / non-contact perception cells ---
    (
        "mfg_robot_camera_weld_inspect",
        "optical observation: cobot-mounted thermal camera inspects the heated FE weld coupon across an air gap",
    ),
    (
        "mfg_virtual_welding_cell_flagship",
        "optical observation: welding cell AMR/robot thermal camera inspects the heated FE weld plate across an air gap",
    ),
    // --- Multi-lane showcases awaiting future cross-domain coupling ---
    (
        "cryo_slosh_tvc_nozzle_3d",
        "multi-lane showcase: two-way 3D VOF cryogenic sloshing + TVC attitude control alongside orbital MLI radiation boil-off (VOF free-surface is mutually exclusive with thermal LBM)",
    ),
];

/// Returns `true` when `demo_id` is explicitly allowlisted to contain disconnected physics groups.
pub(crate) fn is_allowlisted(demo_id: &str) -> bool {
    DISCONNECTED_ALLOWLIST.iter().any(|(id, _)| *id == demo_id)
}

#[test]
fn demo_coupling_guard() {
    let all = demos();
    let registered: HashSet<&str> = all.iter().map(|d| d.id).collect();

    let mut unknown_allowlist: Vec<&str> = Vec::new();
    for &(id, _) in DISCONNECTED_ALLOWLIST {
        if !registered.contains(id) {
            unknown_allowlist.push(id);
        }
    }
    assert!(
        unknown_allowlist.is_empty(),
        "DISCONNECTED_ALLOWLIST contains unregistered demo ids: {unknown_allowlist:?}"
    );

    let mut unexpected: Vec<String> = Vec::new();
    for d in &all {
        let p = (d.build)();
        let groups = omp::validate::disconnected_physics_groups(&p);
        if !groups.is_empty() && !is_allowlisted(d.id) {
            unexpected.push(format!("{}: {} disconnected groups = {:?}", d.id, groups.len(), groups));
        }
    }

    assert!(
        unexpected.is_empty(),
        "examples with unexpected disconnected physics groups (wire the missing coupling, or justify in DISCONNECTED_ALLOWLIST):\n{}",
        unexpected.join("\n")
    );
}
