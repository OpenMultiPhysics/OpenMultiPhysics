//! Node-to-Face Tie (`node_face_tie`, ChLinkNodeFace) transmits load between non-matching tetrahedral meshes.
//!
//! 1. Axial stack. Two tetrahedral blocks of the same 0.2 m × 0.2 m section, a base block z in [0, 0.2] meshed with 0.05 m
//!    elements and a top block z in [0.2, 0.35] with 0.03 m elements (the nodes of the top block's bottom face are tied to
//!    the faces of the base block's top face), E = 5e6 Pa, ν = 0 (no lateral contraction, so the clamped base does not
//!    disturb the field), no gravity. The base is clamped and the top face is pulled with F = 400 N along +z, a uniform
//!    traction. The uniform stress σ = F/A = 1e4 Pa gives ε = σ/E = 2e-3 and a linear displacement field u_z = ε·z,
//!    which lies in the linear-tetrahedron space on both sides of the interface, so the tied model should reproduce it:
//!    mean u_z of the interface = ε·0.2 = 4.0e-4 m, of the top face = ε·0.35 = 7.0e-4 m, clamp reaction |Fz| = 400 N
//!    (equilibrium). Tolerance: 1 % on the displacements (the run gave +0.3 % at the interface where the two meshes meet
//!    and +0.03 % at the top face; the nodal ties are exact only for the linear field up to the mesh mismatch) and
//!    1e-3 on the reaction (the run gave 400.000 N).
//! 2. The `tied_blocks` example (the upper block is pushed sideways by 200 N): the clamp carries the 200 N push, and the two
//!    sides of the tied interface move together (mean x displacement of the base block's top face and of the top
//!    block's bottom face). Tolerances: reaction 1 % (the run gave 0.15 % low, the push is stepped over 0.2 s and the run
//!    ends at 0.5 s), interface displacements within 1 % of each other (the run gave 0.08 %).

use crate::common::*;

/// Attributes of both blocks: linear corotational tetrahedra, E = 5e6 Pa, ν = 0, no self weight.
fn block_params() -> Vec<(&'static str, Value)> {
    vec![
        ("element", ch("Tetra 4 (corotational)")),
        ("E", n(5e6)),
        ("nu", n(0.0)),
        ("rho", n(1000.0)),
        ("gravity", b(false)),
    ]
}

fn tied_stack() -> Project {
    let mut bld = B::new("tied stack", "");
    let low = bld.add("fe_solid", "Base block", 200.0, 260.0, &block_params());
    bld.set_geom(
        low,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.2, 0.2, 0.2],
            vec![plane_iface("base", [0.0; 3], [0.0, 0.0, 1.0]), plane_iface("top", [0.0, 0.0, 0.2], [0.0, 0.0, 1.0])],
            0.05,
        ),
    );
    let up = bld.add("fe_solid", "Top block", 200.0, 100.0, &block_params());
    bld.set_geom(
        up,
        solid_box_asset(
            [0.0, 0.0, 0.2],
            [0.2, 0.2, 0.35],
            vec![
                plane_iface("bottom", [0.0, 0.0, 0.2], [0.0, 0.0, 1.0]),
                plane_iface("top", [0.0, 0.0, 0.35], [0.0, 0.0, 1.0]),
            ],
            0.03,
        ),
    );
    let clamp = bld.add("fixed_support", "Clamp", 60.0, 340.0, &[]);
    bld.con(clamp, "to", low, "base");
    let tie = bld.add("node_face_tie", "Glue", 400.0, 180.0, &[("max_gap", n(0.005))]);
    bld.con(tie, "nodes", up, "bottom");
    bld.con(tie, "faces", low, "top");
    let pull =
        bld.add("force", "Pull", 400.0, 60.0, &[("dir", v3(0.0, 0.0, 400.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pull, "to", up, "top");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    p
}

#[test]
fn node_face_tie_axial_stack() {
    let (e, force, area) = (5e6f64, 400.0f64, 0.04f64);
    let eps = force / area / e;
    let r = run(&tied_stack(), 0);
    let u_if = last(&r, "Base block", "top mean displacement z");
    let u_if_top_side = last(&r, "Top block", "bottom mean displacement z");
    let u_top = last(&r, "Top block", "top mean displacement z");
    let fz = last(&r, "Clamp", "reaction Fz");
    assert!(rel(u_if, eps * 0.2) < 0.01, "interface (base block side): u_z = {u_if} m vs ε·0.2 = {}", eps * 0.2);
    assert!(
        rel(u_if_top_side, eps * 0.2) < 0.01,
        "interface (top block side): u_z = {u_if_top_side} m vs ε·0.2 = {}",
        eps * 0.2
    );
    assert!(rel(u_top, eps * 0.35) < 0.01, "top face: u_z = {u_top} m vs ε·0.35 = {}", eps * 0.35);
    assert!(rel(fz.abs(), force) < 1e-3, "clamp reaction Fz = {fz} N vs -{force} N");
}

#[test]
fn tied_blocks_example_transmits_load() {
    let r = run(&demo_id("tied_blocks"), 0);
    let push = 200.0;
    let sup = r
        .channels
        .iter()
        .find(|c| c.name == "reaction Fx")
        .map(|c| c.comp.clone())
        .expect("support with reaction channels");
    let fx = last(&r, &sup, "reaction Fx");
    assert!(rel(fx.abs(), push) < 0.01, "clamp reaction Fx = {fx} N vs the {push} N push");
    let (ux_low, ux_up) =
        (last(&r, "Base block", "top mean displacement x"), last(&r, "Top block", "bottom mean displacement x"));
    assert!(
        ux_low > 0.0 && rel(ux_low, ux_up) < 0.01,
        "tied interface: mean u_x {ux_low} m (base block) vs {ux_up} m (top block)"
    );
}
