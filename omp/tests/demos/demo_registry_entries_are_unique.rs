//! The example registry: every example is listed once (unique id and title) with a topic from the list of problem
//! types, a dimension like `0D+3D`, a snake_case id, a title without stray spaces or final period or repeated group
//! prefix, and a physics group. Structural check of the registry, no numerical reference.

use crate::common::*;
use std::collections::HashSet;

/// Problem types (second tier of the example browser). A new topic is added here on purpose, so that
/// a typo does not create a group of its own.
const TOPICS: &[&str] = &[
    "Acoustics",
    "Acoustics (WBM)",
    "Applications",
    "Combustion",
    "Composites",
    "Contact",
    "Control systems",
    "Convective heat transfer",
    "Electrical circuits",
    "Electrical drives",
    "Electrostatics",
    "Engines",
    "Equilibrium",
    "Exhaust acoustics",
    "FEA beams",
    "FEA shells",
    "FEA solids",
    "Flames",
    "Flow past bodies",
    "Fluid–structure interaction",
    "Free surface and particles",
    "Frequency response",
    "Gas dynamics",
    "Heat transfer",
    "Hydraulics",
    "Ignition",
    "Internal flow (finite volume)",
    "Joints",
    "Magnetics",
    "Manufacturing",
    "Mechanisms",
    "Modal",
    "Peridynamics",
    "Power-train",
    "Propellers and rotors",
    "Propulsion",
    "Reactive heat transfer",
    "Reactors",
    "Refrigeration",
    "Reliability & fatigue",
    "Robotics",
    "Semiconductors",
    "Springs",
    "Thermo-elastic",
    "Thermodynamic properties",
    "Transport properties",
    "Vehicle",
    "Vibro-acoustics",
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
        assert!(
            !d.dim.is_empty() && d.dim.split('+').all(|x| matches!(x, "0D" | "1D" | "2D" | "3D")),
            "{}: dim '{}' is not like '0D+3D'",
            d.id,
            d.dim
        );
        assert!(d.name.trim() == d.name && !d.name.is_empty(), "{}: title has stray spaces", d.id);
        assert!(!d.name.ends_with('.'), "{}: title ends with a period", d.id);
        assert!(
            d.id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
            "{}: id is not snake_case",
            d.id
        );
        // the example prefix of the physics families
        if d.id.starts_with("cfd_") || d.id.starts_with("ref_") {
            assert!(
                !d.name.starts_with("CFD:") && !d.name.starts_with("Refrigeration:"),
                "{}: the prefix repeats the group ('{}')",
                d.id,
                d.name
            );
        }
    }
    assert_eq!(all.len(), omp::demos::demo_physics().len(), "every example has a physics group");
}
