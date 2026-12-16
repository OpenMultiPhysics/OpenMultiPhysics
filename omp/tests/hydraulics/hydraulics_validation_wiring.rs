//! Validation of liquid lines: an unwired branch port and a line without a pressure reference are errors.

use crate::common::*;
use omp::validate::validate;

fn line(wired_out: bool, with_tank: bool) -> Project {
    let mut b = B::new("validation", "");
    let pump = b.add("hyd_pump", "Pump", 0.0, 0.0, &[]);
    let pipe = b.add("hyd_pipe", "Pipe", 400.0, 0.0, &[]);
    // the loop closes on a tank (pressure reference) or on a plain junction (no reference)
    let node = if with_tank {
        b.add("hyd_tank", "Tank", 200.0, 100.0, &[])
    } else {
        b.add("hyd_junction", "J", 200.0, 100.0, &[])
    };
    b.con(node, "node", pump, "in");
    b.con(pump, "out", pipe, "in");
    if wired_out {
        b.con(pipe, "out", node, "node");
    }
    b.p.study.kind = StudyKind::Transient;
    b.p
}

#[test]
fn validation_wiring() {
    let ok = validate(&line(true, true));
    assert!(
        !ok.iter().any(|i| i.error),
        "a closed loop with a tank is valid: {:?}",
        ok.iter().map(|i| &i.msg).collect::<Vec<_>>()
    );
    let open = validate(&line(false, true));
    assert!(
        open.iter().any(|i| i.error && i.msg.contains("not wired")),
        "unwired outlet: {:?}",
        open.iter().map(|i| &i.msg).collect::<Vec<_>>()
    );
    let no_ref = validate(&line(true, false));
    assert!(no_ref.iter().any(|i| i.error), "a line without a pressure reference is an error");
}
