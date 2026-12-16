//! Rotational spring-dampers (`rsda`), bushings and screws are drawn as glyphs in the 3D viewer (a clock spring about the
//! axis, a rubber sleeve between two anchors, a threaded rod with a nut) instead of a joint dot with an axis arrow.
//! Specification of the assembler, checked by assembling small models:
//! * each of the three components produces one `Visual::Glyph` of its own kind (`Rsda`, `Bushing`, `Screw`) and no
//!   `Visual::Joint`;
//! * `at` is the anchor on the body wired to 'B' (ground when unconnected), `first` the anchor on the body wired to 'A',
//!   and the glyph axis is the joint axis at the reference pose;
//! * a screw passes its thread pitch (the viewer turns the nut by it), the other two leave it 0;
//! * results saved before the glyph had a pitch (glyphs without the field) still deserialize, with pitch 0.

use crate::common::*;
use omp::assemble::{Visual, assemble};
use omp::mechviz::glyph::{Glyph, GlyphKind};

fn rsda_project() -> (Project, u32) {
    let mut bld = B::new("rsda glyph", "");
    let body = bld.add(
        "body",
        "Rotor",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(2.0)), ("inertia", v3(0.1, 0.1, 0.5))],
    );
    let hinge = bld.add("revolute", "Hinge", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let spring = bld.add(
        "rsda",
        "Spring",
        100.0,
        100.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("k", n(50.0)), ("c", n(1.0))],
    );
    bld.con(hinge, "A", body, "frame");
    bld.con(spring, "A", body, "frame");
    (bld.p, spring)
}

fn bushing_project() -> (Project, u32) {
    let mut bld = B::new("bushing glyph", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let blk = bld.add(
        "body",
        "Block",
        100.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(2.0)), ("pos", v3(0.0, 0.0, 1.0))],
    );
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let bu = bld.add(
        "bushing",
        "Mount",
        50.0,
        0.0,
        &[
            ("pos", v3(0.0, 0.0, 1.0)),
            ("kt", v3(1e6, 1e6, 1e4)),
            ("kr", v3(1e4, 1e4, 100.0)),
            ("ct", v3(10.0, 10.0, 10.0)),
            ("cr", v3(1.0, 1.0, 1.0)),
        ],
    );
    bld.con(bu, "A", blk, "frame");
    bld.con(bu, "B", gnd, "frame");
    (bld.p, bu)
}

fn screw_project(pitch: f64) -> (Project, u32) {
    let mut bld = B::new("screw glyph", "");
    let nut = bld.add("body", "Nut", 100.0, 0.0, &[("density", n(7800.0))]);
    bld.set_geom(nut, cyl_asset("Nut", [0.0, 0.0, -0.015], [0.0, 0.0, 0.015], 0.05));
    let sc = bld.add(
        "screw",
        "Thread",
        0.0,
        0.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("pitch", n(pitch))],
    );
    bld.con(sc, "A", nut, "frame");
    (bld.p, sc)
}

/// The visuals that belong to component `comp`.
fn visuals_of(p: &Project, comp: u32) -> Vec<Visual> {
    let built = assemble(p, 0).expect("assembly");
    built
        .visuals
        .into_iter()
        .filter(|v| match v {
            Visual::Glyph { comp: c, .. } | Visual::Joint { comp: c, .. } => *c == comp,
            _ => false,
        })
        .collect()
}

/// The single glyph of `comp`.
fn glyph_of(p: &Project, comp: u32) -> Visual {
    let v = visuals_of(p, comp);
    assert_eq!(v.len(), 1, "one visual for the component, got {v:?}");
    assert!(matches!(v[0], Visual::Glyph { .. }), "drawn as a glyph, not as a joint dot: {:?}", v[0]);
    v.into_iter().next().unwrap()
}

#[test]
fn rsda_is_drawn_as_a_clock_spring_between_the_rotor_and_ground() {
    let (p, sp) = rsda_project();
    let Visual::Glyph { at, first, glyph, name, .. } = glyph_of(&p, sp) else { unreachable!() };
    assert_eq!(glyph.kind, GlyphKind::Rsda);
    assert_eq!(glyph.axis, [0.0, 0.0, 1.0]);
    assert_eq!(glyph.pitch, 0.0);
    assert_eq!(at.body, -1, "'B' is unconnected: the drum is on the ground");
    assert!(first.body >= 0, "'A' is the rotor: the hub moves with it");
    assert_eq!(name, "Spring");
}

#[test]
fn bushing_is_drawn_as_a_rubber_sleeve_between_the_block_and_ground() {
    let (p, bu) = bushing_project();
    let Visual::Glyph { at, first, glyph, .. } = glyph_of(&p, bu) else { unreachable!() };
    assert_eq!(glyph.kind, GlyphKind::Bushing);
    assert_eq!(glyph.axis, [0.0, 0.0, 1.0]);
    assert_eq!(at.body, -1, "'B' is the ground: the outer sleeve is fixed");
    assert!(first.body >= 0, "'A' is the block: the inner sleeve moves with it");
    // both anchors are the same point of the reference pose: the ground anchor holds it in world coordinates
    assert!((at.local[2] - 1.0).abs() < 1e-9, "outer sleeve at {:?}", at.local);
}

#[test]
fn screw_is_drawn_as_a_threaded_rod_with_a_nut_of_the_given_pitch() {
    for pitch in [0.01, 0.0025] {
        let (p, sc) = screw_project(pitch);
        let Visual::Glyph { glyph, first, at, .. } = glyph_of(&p, sc) else { unreachable!() };
        assert_eq!(glyph.kind, GlyphKind::Screw);
        assert_eq!(glyph.axis, [0.0, 0.0, 1.0]);
        assert!((glyph.pitch - pitch).abs() < 1e-15, "pitch {} vs {pitch}", glyph.pitch);
        assert!(first.body >= 0 && at.body == -1, "nut on the body, rod on the ground");
    }
}

#[test]
fn glyph_saved_without_the_pitch_still_loads() {
    let (p, sc) = screw_project(0.01);
    let v = glyph_of(&p, sc);
    let mut j = serde_json::to_value(&v).unwrap();
    let glyph = j
        .get_mut("Glyph")
        .and_then(|x| x.get_mut("glyph"))
        .and_then(|x| x.as_object_mut())
        .expect("externally tagged Glyph");
    assert!(glyph.remove("pitch").is_some(), "the new glyph writes its pitch");
    let old: Visual = serde_json::from_value(j).expect("old glyph without pitch");
    let Visual::Glyph { glyph, comp, .. } = old else { panic!("not a glyph: {old:?}") };
    assert_eq!(glyph.pitch, 0.0, "a missing pitch defaults to 0 (the viewer draws a default thread)");
    assert_eq!(glyph.kind, GlyphKind::Screw);
    assert_eq!(comp, sc);
    let _: Glyph = glyph;
}
