#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Tied non-matching meshes",
        "Two tetrahedral blocks with different element sizes are glued along their interface by node-to-face ties (ChLinkNodeFace): the fine upper block is pushed sideways while the coarse lower block is clamped at its base. Checks: the 200 N push (stepped over 0.2 s) must be carried by the clamp (run: reaction 199.7 N, -0.15 %), and the tied interface moves as one: mean x displacement of the lower block's top 1.4762 mm against 1.4751 mm for the upper block's bottom (0.07 % apart).",
    );
    let low = b.add("fe_solid", "Base block", 200.0, 260.0, &[("element", ch("Tetra 4 (corotational)")), ("size", n(0.05)), ("min_size", n(0.05)), ("E", n(5e6)), ("rho", n(1000.0)), ("gravity", Value::Bool(false))]);
    b.set_fe(low, solid_box([0.0, 0.0, 0.0], [0.2, 0.2, 0.2], vec![plane_area("base", [0.0; 3], [0.0, 0.0, 1.0]), plane_area("top", [0.0, 0.0, 0.2], [0.0, 0.0, 1.0])]));
    let up = b.add("fe_solid", "Top block", 200.0, 100.0, &[("element", ch("Tetra 4 (corotational)")), ("size", n(0.03)), ("min_size", n(0.03)), ("E", n(5e6)), ("rho", n(1000.0)), ("gravity", Value::Bool(false))]);
    b.set_fe(up, solid_box([0.0, 0.0, 0.2], [0.2, 0.2, 0.35], vec![plane_area("bottom", [0.0, 0.0, 0.2], [0.0, 0.0, 1.0]), plane_area("side", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])]));
    b.fix(low, "base", 60.0, 340.0);
    let tie = b.add("node_face_tie", "Glue", 400.0, 180.0, &[("max_gap", n(0.005))]);
    b.con(tie, "nodes", up, "bottom");
    b.con(tie, "faces", low, "top");
    let ld = b.add("force", "Push", 400.0, 60.0, &[("dir", v3(200.0, 0.0, 0.0)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.2, y1: 1.0 }))]);
    b.con(ld, "to", up, "side");
    let s = &mut b.p.study;
    s.t_end = 0.5;
    s.dt = 2e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
