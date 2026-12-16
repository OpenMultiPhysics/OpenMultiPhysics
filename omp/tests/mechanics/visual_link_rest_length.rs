//! Link visuals carry the free length of a spring / housing length of an actuator: `Visual::Link { l0, r }` (the 3D viewer
//! draws coils and the cylinder from it). Specification of the assembler, checked by assembling small models:
//! * a `tsda` passes its `l0` attribute (a negative free length is not drawn: 0), its coil radius `r` stays 0 (the viewer
//!   derives it from the first frame);
//! * a `hydraulic_actuator` passes the sum of its chamber lengths l1 + l2 (initial cylinder length 0.3 + 0.4 = 0.7 m);
//! * results saved before the fields existed (visuals without `l0` / `r`) still deserialize, with both 0.

use crate::common::*;
use omp::assemble::{LinkStyle, Visual, assemble};

fn tsda_project(l0: f64) -> (Project, u32) {
    let mut bld = B::new("spring visual", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let mass = bld.add(
        "body",
        "Mass",
        100.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(1.0)), ("pos", v3(0.0, 0.0, -1.0))],
    );
    bld.set_geom(mass, sphere_asset("Mass", [0.0; 3], 0.05));
    let guide = bld.add("prismatic", "Guide", 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let sp = bld.add(
        "tsda",
        "Spring",
        0.0,
        100.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, -1.0)), ("k", n(100.0)), ("c", n(0.0)), ("l0", n(l0))],
    );
    bld.con(guide, "A", mass, "frame");
    bld.con(guide, "B", gnd, "frame");
    bld.con(sp, "A", gnd, "frame");
    bld.con(sp, "B", mass, "frame");
    (bld.p, sp)
}

fn hydraulic_project(l1: f64, l2: f64) -> (Project, u32) {
    let (m, g) = (500.0, 9.81);
    let mut bld = B::new("cylinder visual", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let mass = bld.add(
        "body",
        "Mass",
        100.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m)), ("pos", v3(0.0, 0.0, 0.5))],
    );
    bld.set_geom(mass, box_asset("Mass", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let guide = bld.add("prismatic", "Guide", 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let cyl = bld.add(
        "hydraulic_actuator",
        "Cylinder",
        0.0,
        100.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, 0.5)),
            ("l1", n(l1)),
            ("l2", n(l2)),
            ("f0", n(m * g)),
            ("piston_d", n(0.1)),
            ("rod_d", n(0.05)),
            ("input", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    bld.con(guide, "A", mass, "frame");
    bld.con(guide, "B", gnd, "frame");
    bld.con(cyl, "A", gnd, "frame");
    bld.con(cyl, "B", mass, "frame");
    (bld.p, cyl)
}

/// The link visual of component `comp`.
fn link_of(p: &Project, comp: u32) -> Visual {
    let built = assemble(p, 0).expect("assembly");
    built
        .visuals
        .into_iter()
        .find(|v| matches!(v, Visual::Link { comp: c, .. } if *c == comp))
        .unwrap_or_else(|| panic!("no link visual for component {comp}"))
}

#[test]
fn tsda_link_visual_carries_the_free_length() {
    for l0 in [1.0, 0.35] {
        let (p, sp) = tsda_project(l0);
        let Visual::Link { style, l0: got, r, .. } = link_of(&p, sp) else { unreachable!() };
        assert_eq!(style, LinkStyle::Spring);
        assert!((got - l0).abs() < 1e-12, "free length {got} vs {l0}");
        assert_eq!(r, 0.0, "coil radius is left to the viewer");
    }
}

#[test]
fn tsda_negative_free_length_is_drawn_as_zero() {
    let (p, sp) = tsda_project(-0.5);
    let Visual::Link { l0, .. } = link_of(&p, sp) else { unreachable!() };
    assert_eq!(l0, 0.0, "negative free length is clamped to 0");
}

#[test]
fn hydraulic_actuator_link_visual_carries_the_cylinder_length() {
    let (p, cyl) = hydraulic_project(0.3, 0.4);
    let Visual::Link { style, l0, r, .. } = link_of(&p, cyl) else { unreachable!() };
    assert_eq!(style, LinkStyle::Actuator);
    assert!((l0 - 0.7).abs() < 1e-12, "housing length {l0} vs l1 + l2 = 0.7 m");
    assert_eq!(r, 0.0);
}

#[test]
fn link_visual_saved_without_the_new_fields_still_loads() {
    let (p, sp) = tsda_project(1.0);
    let v = link_of(&p, sp);
    let mut j = serde_json::to_value(&v).unwrap();
    let inner = j.get_mut("Link").and_then(|x| x.as_object_mut()).expect("externally tagged Link");
    assert!(inner.remove("l0").is_some() && inner.remove("r").is_some(), "the new visual writes l0 and r");
    let old: Visual = serde_json::from_value(j).expect("old visual without l0 / r");
    let Visual::Link { l0, r, style, comp, .. } = old else { panic!("not a link: {old:?}") };
    assert_eq!((l0, r), (0.0, 0.0), "missing fields default to 0 (the viewer derives them)");
    assert_eq!(style, LinkStyle::Spring);
    assert_eq!(comp, sp);
}
