//! General model-check rule: The model check says how to fix what it reports: an empty model asks to add components, and an unconnected probe is an
//! error naming the missing interface `at`.

use crate::common::*;

#[test]
fn model_check_hints_say_how_to_fix() {
    let p = Project::default();
    assert!(validation_texts(&p).iter().any(|m| m.contains("model is empty") && m.contains("add components")));
    let mut p = Project::default();
    let pr = p.add("point_probe", [0.0, 0.0]);
    p.rename(pr, "Probe");
    assert!(
        validation_texts(&p).iter().any(|m| m.starts_with("ERROR Probe: is not connected") && m.contains("'at'")),
        "{:?}",
        validation_texts(&p)
    );
}
