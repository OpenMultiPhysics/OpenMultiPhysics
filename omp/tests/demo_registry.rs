//! The example registry: every example is listed once, with a title, a topic and a dimension in the
//! same style, and its description says what it shows.

mod common;
use common::*;
use std::collections::HashSet;

/// Problem types (second tier of the example browser). A new topic is added here on purpose, so that
/// a typo does not create a group of its own.
const TOPICS: &[&str] = &[
    "Acoustics (WBM)", "Applications", "Combustion", "Contact", "Convective heat transfer", "Electrical circuits", "Electrical drives", "Electrostatics",
    "Engines", "Equilibrium", "Exhaust acoustics", "FEA beams", "FEA shells", "FEA solids", "Flames", "Flow past bodies", "Fluid–structure interaction",
    "Frequency response", "Gas dynamics", "Heat transfer", "Ignition", "Joints", "Mechanisms", "Modal", "Peridynamics", "Power-train",
    "Propellers and rotors", "Propulsion", "Reactive heat transfer", "Reactors", "Refrigeration", "Robotics", "Springs", "Thermo-elastic",
    "Thermodynamic properties", "Transport properties", "Vehicle",
];

#[test]
fn registry_entries_are_unique_and_in_one_style() {
    let all = demos();
    let mut ids = HashSet::new();
    let mut names = HashSet::new();
    for d in &all {
        assert!(ids.insert(d.id), "duplicate example id {}", d.id);
        assert!(names.insert(d.name), "duplicate example title '{}'", d.name);
        assert!(TOPICS.contains(&d.topic), "{}: topic '{}' is not in the list of problem types", d.id, d.topic);
        // dimension: 0D, 1D, 2D or 3D, combined with '+' (never '/')
        assert!(!d.dim.is_empty() && d.dim.split('+').all(|x| matches!(x, "0D" | "1D" | "2D" | "3D")), "{}: dim '{}' is not like '0D+3D'", d.id, d.dim);
        assert!(d.name.trim() == d.name && !d.name.is_empty(), "{}: title has stray spaces", d.id);
        assert!(!d.name.ends_with('.'), "{}: title ends with a period", d.id);
        assert!(d.id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'), "{}: id is not snake_case", d.id);
        // the example prefix of the physics families
        if d.id.starts_with("cfd_") || d.id.starts_with("ref_") {
            assert!(!d.name.starts_with("CFD:") && !d.name.starts_with("Refrigeration:"), "{}: the prefix repeats the group ('{}')", d.id, d.name);
        }
    }
    assert_eq!(all.len(), omp::demos::demo_physics().len(), "every example has a physics group");
}

#[test]
fn every_example_has_a_description_and_belongs_to_a_physics_group() {
    let phys = omp::demos::demo_physics();
    for (i, d) in demos().iter().enumerate() {
        let p = (d.build)();
        assert!(p.description.trim().len() >= 30, "{}: the model description is empty or too short", d.id);
        assert!(!phys[i].is_empty(), "{}: no physics group", d.id);
        assert!(!p.components.is_empty(), "{}: no components", d.id);
    }
}

#[test]
fn every_example_file_is_registered() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demos");
    let ids: HashSet<&str> = demos().iter().map(|d| d.id).collect();
    for sub in ["", "wbm"] {
        for e in std::fs::read_dir(dir.join(sub)).expect("demos folder") {
            let path = e.expect("entry").path();
            if path.extension().and_then(|x| x.to_str()) != Some("rs") {
                continue;
            }
            let stem = path.file_stem().and_then(|x| x.to_str()).unwrap_or("").to_string();
            if matches!(stem.as_str(), "mod" | "layout" | "layout_flow" | "layout_hand" | "engine_kit") {
                continue;
            }
            assert!(ids.contains(stem.as_str()), "src/demos/{sub}/{stem}.rs is not registered in demos/mod.rs");
        }
    }
}
