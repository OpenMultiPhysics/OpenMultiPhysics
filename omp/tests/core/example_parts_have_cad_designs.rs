//! The parts of the examples open as native CAD designs (`omp::demos::cad_designs`):
//! 1. no design was made from another shape than the example has now (else run the example `update_cad_designs`);
//! 2. a linked geometry keeps its shape, and the design holds the body that it names, with the same volume;
//! 3. an example that is a CAD assembly has its joints and motor between the right parts.

use crate::common::{demo_id, rel};
use omp::geom::CadSourceTarget;
use omp::geom::eval::{case_env, eval_preview};
use solidcraft_embed::SolidCraftHost;

#[test]
fn designs_of_example_parts_are_current() {
    let outdated = omp::demos::cad_designs::outdated();
    assert!(outdated.is_empty(), "run `cargo run --release -p omp --example update_cad_designs` for {outdated:?}");
}

#[test]
fn design_of_an_example_part_has_its_volume() {
    for id in ["slider_crank", "csg_bracket", "robot_scara"] {
        let p = demo_id(id);
        let linked: Vec<_> = p.geometries.iter().filter(|g| g.cad_source.is_some()).collect();
        assert!(!linked.is_empty(), "{id} has designs");
        for g in linked {
            let source = g.cad_source.as_ref().expect("linked");
            let CadSourceTarget::Body { name, .. } = &source.target else { panic!("{id}: {source:?}") };
            let doc = p.cad_document(&source.doc_id).expect("design");
            let bodies = SolidCraftHost::from_design_json(&doc.design_json).expect("open").bodies_si();
            let body = bodies.iter().find(|b| &b.name == name).expect("the body of the design");
            let shown = eval_preview(g, &case_env(&p.cases, 0), Some(&p.geometries)).expect("shape").props.volume;
            assert!(rel(shown, body.volume_m3) < 0.01, "{id}, {name}: {shown} m³ and {} m³", body.volume_m3);
        }
    }
}

#[test]
fn four_bar_assembly_is_wired_like_its_design() {
    let p = demo_id("fourbar");
    let on = |name: &str, interface: &str| {
        let id = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no '{name}'")).id;
        let end = p.connections.iter().find_map(|k| match (&k.a, &k.b) {
            (a, b) if a.comp == id && a.interface == interface => Some(b.comp),
            (a, b) if b.comp == id && b.interface == interface => Some(a.comp),
            _ => None,
        });
        end.and_then(|c| p.comp(c)).map(|c| c.name.clone()).unwrap_or_default()
    };
    for (joint, moves, base) in [
        ("Crank pivot", "Crank", "Frame"),
        ("Crank pin", "Coupler", "Crank"),
        ("Rocker pin", "Coupler", "Rocker"),
        ("Rocker pivot", "Rocker", "Frame"),
    ] {
        assert_eq!((on(joint, "A").as_str(), on(joint, "B").as_str()), (moves, base), "{joint}");
    }
    assert_eq!((on("Crank pivot motor", "rotor").as_str(), on("Crank pivot motor", "stator").as_str()), ("Crank", "Frame"));
}
