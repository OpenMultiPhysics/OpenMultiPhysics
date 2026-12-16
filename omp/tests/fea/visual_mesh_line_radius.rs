//! Mesh visuals of 1D FE parts carry the section radius (`Visual::Mesh::line_radius`, the viewer draws beams as tubes).
//! Specification of the assembler, checked by assembling small models: ANCF cable and truss bar d/2; a circular beam
//! section wy/2; a rectangular beam section max(wy, wz)/2 (circumscribed half width); a spring-damper element 0
//! (thin line); solid parts 0. Results saved before the field existed deserialize with 0 (thin lines).

use crate::common::*;
use omp::assemble::{Visual, assemble};

/// `line_radius` of the mesh visual of a 1D part with the given element type and attributes.
fn line_radius(element: &str, extra: &[(&str, Value)]) -> f32 {
    let mut bld = B::new("section", "");
    let mut prm: Vec<(&str, Value)> = vec![("element", ch(element)), ("size", n(0.25)), ("min_size", n(0.25))];
    prm.extend(extra.iter().cloned());
    let part = bld.add("fe_line", "Part", 300.0, 100.0, &prm);
    bld.set_fe(part, line(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![]));
    bld.fix(part, "end A", 100.0, 100.0);
    mesh_radius(&bld.p, part)
}

fn mesh_radius(p: &Project, comp: u32) -> f32 {
    let built = assemble(p, 0).expect("assembly");
    for v in &built.visuals {
        if let Visual::Mesh { comp: c, line_radius, .. } = v
            && *c == comp
        {
            return *line_radius;
        }
    }
    panic!("no mesh visual for component {comp}");
}

fn near(got: f32, want: f64) {
    assert!((got as f64 - want).abs() < 1e-7, "line radius {got} vs {want}");
}

#[test]
fn cable_and_truss_radius_is_half_the_diameter() {
    near(line_radius("ANCF cable", &[("d", n(0.004))]), 0.002);
    near(line_radius("Truss bar", &[("d", n(0.03))]), 0.015);
}

#[test]
fn circular_beam_section_radius_is_half_the_diameter() {
    near(line_radius("Euler beam", &[("section", ch("Circular")), ("wy", n(0.04))]), 0.02);
}

#[test]
fn rectangular_beam_section_radius_is_half_the_larger_width() {
    near(line_radius("Euler beam", &[("section", ch("Rectangular")), ("wy", n(0.02)), ("wz", n(0.05))]), 0.025);
    near(line_radius("Euler beam", &[("section", ch("Rectangular")), ("wy", n(0.06)), ("wz", n(0.01))]), 0.03);
}

#[test]
fn spring_damper_element_is_a_thin_line() {
    near(line_radius("Spring-damper", &[]), 0.0);
}

#[test]
fn solid_parts_have_no_line_radius() {
    let mut bld = B::new("block", "");
    let blk = bld.add(
        "fe_solid",
        "Block",
        300.0,
        100.0,
        &[("element", ch("Tetra 4 (corotational)")), ("size", n(0.1)), ("min_size", n(0.1))],
    );
    bld.set_fe(blk, solid_box([0.0; 3], [0.2, 0.2, 0.2], vec![plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0])]));
    bld.fix(blk, "x0", 100.0, 100.0);
    near(mesh_radius(&bld.p, blk), 0.0);
}

#[test]
fn mesh_visual_saved_without_line_radius_still_loads() {
    let mut bld = B::new("section", "");
    let part = bld.add(
        "fe_line",
        "Part",
        300.0,
        100.0,
        &[("element", ch("ANCF cable")), ("d", n(0.004)), ("size", n(0.25)), ("min_size", n(0.25))],
    );
    bld.set_fe(part, line(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![]));
    bld.fix(part, "end A", 100.0, 100.0);
    let built = assemble(&bld.p, 0).expect("assembly");
    let v =
        built.visuals.iter().find(|v| matches!(v, Visual::Mesh { comp, .. } if *comp == part)).expect("mesh visual");
    let mut j = serde_json::to_value(v).unwrap();
    let inner = j.get_mut("Mesh").and_then(|x| x.as_object_mut()).expect("externally tagged Mesh");
    assert!(inner.remove("line_radius").is_some(), "the new visual writes line_radius");
    let old: Visual = serde_json::from_value(j).expect("old mesh visual without line_radius");
    let Visual::Mesh { line_radius, comp, .. } = old else { panic!("not a mesh: {old:?}") };
    assert_eq!(line_radius, 0.0, "missing field defaults to thin lines");
    assert_eq!(comp, part);
}
