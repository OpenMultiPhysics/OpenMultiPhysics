#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Truss bridge", "After demo_FEA_truss: a Warren truss of ChElementBar bars (one FE Line Part made of polylines) pinned at both ends and loaded with 10 kN at mid-span (static). Round bars of 20 mm diameter (A = π d²/4), E = 210 GPa: the mid-span joint moves down 1.05 mm (virtual work, Σ N² L / (E A F)), the largest bar force is 12.5 kN (centre bar of the top chord) and each support carries 5 kN.");
    let tr = b.add("fe_line", "Truss", 320.0, 200.0, &[("element", ch("Truss bar")), ("d", n(0.02)), ("E", n(2.1e11)), ("gravity", Value::Bool(false))]);
    let mut feats = vec![];
    let l = 1.0;
    for k in 0..4 {
        let x = k as f64 * l;
        feats.push(geom_union(GeomOp::Polyline { pts: vec![pv3([x, 0.0, 0.0]), pv3([x + 0.5 * l, 0.0, 0.8]), pv3([x + l, 0.0, 0.0]), pv3([x, 0.0, 0.0])], closed: false }));
        if k < 3 {
            feats.push(geom_union(GeomOp::Line { a: pv3([x + 0.5 * l, 0.0, 0.8]), b: pv3([x + 1.5 * l, 0.0, 0.8]) }));
        }
    }
    let asset = GeometryAsset {
        name: "Truss".into(),
        dim: GeomDim::D1,
        features: feats,
        interfaces: vec![
            near_iface("left", [0.0; 3]),
            near_iface("right", [4.0, 0.0, 0.0]),
            near_iface("mid", [2.0, 0.0, 0.0]),
            GeomInterfaceDef { name: "inner joints".into(), entity_kind: GeomEntityKind::Point, selectors: vec![GeomSelector::Box { min: [0.01, -1.0, -1.0], max: [3.99, 1.0, 1.0] }], surface_only: false, frame_axis: None, default_domain: None },
        ],
        ..Default::default()
    };
    b.set_geom_mesh(tr, asset, ElemShape::Seg2, 1.0, 1.0, 1.3);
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
