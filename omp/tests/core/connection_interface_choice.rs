//! Model-map wiring: when two components are connected without naming interfaces (edit-connections
//! mode, or a line dropped anywhere on a box), the interface pair is chosen automatically when it is
//! clear — a joint's next free end to a body's frame — and left to the user (popup) when several
//! pairs are equally valid, e.g. a force onto an FE part with several connection areas.

use crate::common::*;
use omp::validate::{interface_pairs, obvious_pair};

#[test]
fn connection_interface_choice() {
    let mut bld = B::new("wiring", "");
    let a = bld.add("body", "A", 0.0, 0.0, &[]);
    let c = bld.add("body", "C", 200.0, 0.0, &[]);
    let j = bld.add("revolute", "J", 100.0, 0.0, &[]);
    let mut p = bld.p;
    // first body: the joint's "A" end; second body: its remaining free "B" end
    assert_eq!(obvious_pair(&p, j, None, a, None), Some(("A".into(), "frame".into())));
    p.connect((j, "A"), (a, "frame"));
    assert_eq!(obvious_pair(&p, j, None, c, None), Some(("B".into(), "frame".into())));
    p.connect((j, "B"), (c, "frame"));
    // nothing left to connect between the joint and the first body
    assert!(interface_pairs(&p, j, None, a, None).iter().all(|(x, _)| x != "A"));
    // a force onto an FE solid with several areas: the user chooses
    let mut bld = B::new("fe", "");
    let s = bld.add("fe_solid", "S", 0.0, 0.0, &[]);
    bld.set_fe(
        s,
        solid_box(
            [0.0; 3],
            [1.0, 0.1, 0.1],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    let f = bld.add("force", "F", 100.0, 0.0, &[]);
    let q = bld.p;
    assert!(interface_pairs(&q, f, None, s, None).len() >= 2);
    assert_eq!(obvious_pair(&q, f, None, s, None), None);
    assert_eq!(obvious_pair(&q, f, None, s, Some("tip")), Some(("to".into(), "tip".into())));
    // a thermal boundary condition cannot go onto a rigid body: no pair at all
    let mut bld = B::new("bad", "");
    let b = bld.add("body", "B", 0.0, 0.0, &[]);
    let t = bld.add("temperature_bc", "T", 100.0, 0.0, &[]);
    assert!(interface_pairs(&bld.p, t, None, b, None).is_empty());
}
