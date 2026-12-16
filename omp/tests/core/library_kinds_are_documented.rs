//! Every component kind of the library is documented for users and for the assistant: a non-empty description, non-empty
//! reference-page notes (`omp::docs::component_doc`) and an answer to "which result channels does it have" from the MCP
//! channel list (`omp::mcp::channels`): either a channel list or a specific note that says why none can be given before a run.
//! The generic hint "channels appear after the first run (this component needs other components around it ...)" only says
//! that the kind was not looked at, so it counts as missing. Structural check, no numerical reference.
//!
//! Ratchet: the kinds that were already without notes or without a channel answer when the check was added are listed
//! below. The test fails for any other kind that lacks them (a new kind must come documented), and for a listed kind
//! that has gained them or left the library (delete its entry, so that the lists only shrink). A kind listed in the
//! failure message needs notes in `omp/src/docs.rs`, or fixed channels / a `skipped()` note in `omp/src/mcp/channels.rs`.

use omp::docs::component_doc;
use omp::library::{CompDef, library};
use omp::mcp::channels::{channels_of, note};
use std::collections::BTreeSet;

/// Kinds without reference-page notes when the check was added (remove an entry when the kind gets notes).
const KNOWN_WITHOUT_NOTES: &[&str] = &[
    "shaft",
    "shaft_ground",
    "torsion_spring",
    "elastic_gear",
    "gear",
    "motor_angle",
    "engine",
    "planetary",
    "torque_converter",
    "hydraulic_actuator",
    "shaft_body",
    "shaft_body_trans",
    "conveyor",
    "distance_z",
    "point_line",
    "point_plane",
    "oldham",
    "rev_prismatic",
    "align",
    "generic_joint",
    "rev_sph",
    "rev_trans",
    "distance",
    "gear_3d",
    "pulley",
    "screw",
    "rack_pinion",
    "temperature_bc",
    "heat_flux_bc",
    "convection_bc",
    "radiation_bc",
    "heat_source",
    "point_probe",
    "relative_probe",
    "energy_probe",
    "beam_stress",
    "joint_brake",
    "clearance_joint",
    "lin_actuator",
    "point_spline",
    "trajectory",
    "motor_driveline",
    "motor_driveline_lin",
    "feeder",
    "particle_cloud",
    "granular",
    "slope_clamp",
    "node_face_tie",
    "beam_sleeve",
    "peri_solid",
    "added_inertia",
    "hydro_added_mass",
    "ac_domain",
    "ac_obstacle",
    "ac_wall",
    "ac_block",
    "ac_baffle",
    "ac_level",
    "ac_source",
    "ac_plane_wave",
    "ac_mic",
    "el_coupled_inductors",
    "el_transformer",
    "el_ideal_transformer",
    "el_vcvs",
    "el_vccs",
    "el_ccvs",
    "el_cccs",
    "el_switch",
    "el_voltmeter",
    "el_ammeter",
    "el_zprobe",
    "sens_radar",
    "vehicle_custom",
    "vehicle_terrain",
    "vehicle_driver",
    "veh_chassis",
    "veh_axle",
    "veh_steering",
    "veh_driveline",
    "veh_engine",
    "veh_transmission",
    "veh_tire",
    "vehicle_metrics",
];

/// Kinds without a channel list or specific channel note when the check was added (remove an entry when it gets one).
const KNOWN_WITHOUT_CHANNEL_ANSWER: &[&str] = &[
    "ground",
    "rack_pinion",
    "fixed_support",
    "prescribed_motion",
    "force",
    "pressure",
    "temperature_bc",
    "heat_flux_bc",
    "convection_bc",
    "radiation_bc",
    "heat_source",
    "voltage_bc",
    "space_charge",
    "surface_charge",
    "dielectric_region",
    "point_probe",
    "beam_stress",
    "particle_cloud",
    "slope_clamp",
    "node_face_tie",
    "beam_sleeve",
    "el_ground",
    "el_foc",
    "el_vhz",
    "el_dc_ctrl",
    "el_afe_ctrl",
    "el_dab_ctrl",
    "el_zprobe",
    "mag_mmf",
    "th_conduction",
    "th_convection",
    "th_radiation",
    "th_pump",
    "th_heat_pipe",
    "th_moist_coil",
    "th_flow",
    "ctl_fmu",
    "ctl_rom",
    "ctl_wasm",
    "gas_setup",
    "gas_fuel_injector",
    "gas_spark_plug",
    "gas_mic",
    "ref_receiver",
    "ref_accumulator",
    "ref_ihx",
    "vt_cam",
    "vt_tappet",
    "vt_pushrod",
    "vt_rocker",
    "vt_desmo",
    "vt_hydraulic",
    "vt_valve",
    "vt_spring",
    "vt_actuator",
    "hyd_setup",
    "chem_reactor",
];

fn has_notes(d: &CompDef) -> bool {
    !component_doc(d).notes.trim().is_empty()
}

fn has_channel_answer(kind: &str) -> bool {
    channels_of(kind).is_some_and(|c| !c.is_empty()) || {
        let n = note(kind);
        !n.trim().is_empty() && !n.starts_with("channels appear after the first run")
    }
}

/// Entries of `known` that are not in the library, are duplicated or are already satisfied (`satisfied(kind)`).
fn stale(
    known: &[&str],
    what: &str,
    kinds: &BTreeSet<&str>,
    satisfied: &dyn Fn(&str) -> bool,
    fails: &mut Vec<String>,
) {
    let mut seen = BTreeSet::new();
    for k in known {
        if !seen.insert(*k) {
            fails.push(format!("{k}: listed twice in the known list of kinds {what}"));
        } else if !kinds.contains(k) {
            fails.push(format!("{k}: in the known list of kinds {what} but not in the library; remove the entry"));
        } else if satisfied(k) {
            fails.push(format!("{k}: now has {what}; remove it from the known list"));
        }
    }
}

#[test]
fn library_kinds_are_documented() {
    let lib = library();
    let kinds: BTreeSet<&str> = lib.iter().map(|d| d.kind).collect();
    let no_notes: BTreeSet<&str> = KNOWN_WITHOUT_NOTES.iter().copied().collect();
    let no_channels: BTreeSet<&str> = KNOWN_WITHOUT_CHANNEL_ANSWER.iter().copied().collect();
    let mut fails = vec![];
    for d in lib {
        if d.description.trim().is_empty() {
            fails.push(format!("{}: empty description", d.kind));
        }
        if !has_notes(d) && !no_notes.contains(d.kind) {
            fails.push(format!("{}: empty documentation notes (new kind: add notes in docs.rs)", d.kind));
        }
        if !has_channel_answer(d.kind) && !no_channels.contains(d.kind) {
            fails.push(format!(
                "{}: no result channel list and no specific note (new kind: add them in mcp/channels.rs)",
                d.kind
            ));
        }
    }
    let by_kind = |k: &str| lib.iter().find(|d| d.kind == k);
    stale(KNOWN_WITHOUT_NOTES, "documentation notes", &kinds, &|k| by_kind(k).is_some_and(has_notes), &mut fails);
    stale(KNOWN_WITHOUT_CHANNEL_ANSWER, "a result channel answer", &kinds, &|k| has_channel_answer(k), &mut fails);
    assert!(fails.is_empty(), "{} documentation problems: {fails:#?}", fails.len());
}
