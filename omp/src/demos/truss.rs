#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Truss bridge", "After demo_FEA_truss: a Warren truss of ChElementBar bars (one FE Line Part made of polylines) pinned at both ends and loaded with 10 kN at mid-span (static). Round bars of 20 mm diameter (A = π d²/4), E = 210 GPa: the mid-span joint moves down 1.05 mm (virtual work, Σ N² L / (E A F)), the largest bar force is 12.5 kN (centre bar of the top chord) and each support carries 5 kN.");
    let tr = b.add("fe_line", "Truss", 320.0, 200.0, &[("element", ch("Truss bar")), ("d", n(0.02)), ("size", n(1.0)), ("min_size", n(1.0)), ("E", n(2.1e11)), ("gravity", Value::Bool(false))]);
    let mut feats = vec![];
    let l = 1.0;
    for k in 0..4 {
        let x = k as f64 * l;
        feats.push(union(Shape::Polyline { pts: vec![[x, 0.0, 0.0], [x + 0.5 * l, 0.0, 0.8], [x + l, 0.0, 0.0], [x, 0.0, 0.0]] }));
        if k < 3 {
            feats.push(union(Shape::Line { a: [x + 0.5 * l, 0.0, 0.8], b: [x + 1.5 * l, 0.0, 0.8] }));
        }
    }
    let part = crate::fe::FePart { dim: crate::fe::PartDim::Line, features: feats, plane: Default::default(), areas: vec![
            near_area("left", [0.0; 3]),
            near_area("right", [4.0, 0.0, 0.0]),
            near_area("mid", [2.0, 0.0, 0.0]),
            crate::fe::Area { name: "inner joints".into(), sel: vec![Selector::Box { min: [0.01, -1.0, -1.0], max: [3.99, 1.0, 1.0] }], surface_only: false },
        ] };
    b.set_fe(tr, part);
    b.fix(tr, "left", 120.0, 200.0);
    let rr = b.add("fixed_support", "Roller", 520.0, 200.0, &[("cx", Value::Bool(false)), ("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))]);
    b.con(rr, "to", tr, "right");
    // a plane truss: pin-jointed bars have no stiffness out of their plane, so the joints are held in y
    let pl = b.add("fixed_support", "In-plane guide", 520.0, 360.0, &[("cx", Value::Bool(false)), ("cz", Value::Bool(false)), ("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))]);
    b.con(pl, "to", tr, "inner joints");
    let ld = b.add("force", "Load", 320.0, 360.0, &[("dir", v3(0.0, 0.0, -1e4))]);
    b.con(ld, "to", tr, "mid");
    b.note(80.0, 40.0, "'left' fixes x,y,z; the roller at 'right' leaves x free; 'In-plane guide' holds the other joints in y (bars carry no out-of-plane load).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}
