//! General model-check rule: A connection that cannot be made in the app but can sit in a hand-edited file (a shaft interface wired to a 3D body
//! frame, or to an interface that does not exist) is reported with both ends named (`Flywheel.shaft — Arm.frame`) and,
//! for a wrong domain, the bridging kind (`shaft_body`).

use crate::common::*;
use omp::model::{Connection, InterfaceRef};

#[test]
fn model_check_connection_issues_name_both_ends() {
    let mut p = Project::default();
    let sh = p.add("shaft", [0.0, 0.0]);
    let body = p.add("body", [100.0, 0.0]);
    p.rename(sh, "Flywheel");
    p.rename(body, "Arm");
    // such a connection cannot be made in the app; a hand-edited file can contain it
    p.connections.push(Connection {
        a: InterfaceRef { comp: sh, interface: "shaft".into() },
        b: InterfaceRef { comp: body, interface: "frame".into() },
        pts: vec![],
        ends: None,
        auto_sides: false,
        free_segs: vec![],
    });
    let t = validation_texts(&p);
    let m = t.iter().find(|m| m.contains("joins a")).unwrap_or_else(|| panic!("{t:?}"));
    assert!(m.contains("Flywheel.shaft — Arm.frame") && m.contains("shaft_body"), "{m}");
    p.connections[0].b.interface = "nope".into();
    let t = validation_texts(&p);
    assert!(t.iter().any(|m| m.contains("Flywheel.shaft — Arm.nope") && m.contains("does not exist")), "{t:?}");
}
