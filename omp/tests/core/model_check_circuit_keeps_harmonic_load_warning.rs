//! General model-check rule: A steady-state (frequency) study of a mass with a circuit next to it, but no harmonic load, still warns that the
//! mechanics respond with zero; a circuit alone has its own AC sweep and gets no such warning.

use crate::common::*;

#[test]
fn model_check_circuit_keeps_harmonic_load_warning() {
    // steady-state study of a mass with a circuit next to it, but no harmonic load: the mechanics respond with zero
    let mut b = B::new("x", "");
    b.add("body", "M", 0.0, 0.0, &[]);
    b.add("el_ground", "G", 100.0, 0.0, &[]);
    b.p.study.kind = StudyKind::Frequency;
    assert!(
        validation_texts(&b.p).iter().any(|m| m.contains("without a harmonic load")),
        "{:?}",
        validation_texts(&b.p)
    );
    // a circuit alone has its own AC sweep: no such warning
    let mut b = B::new("x", "");
    b.add("el_ground", "G", 100.0, 0.0, &[]);
    b.p.study.kind = StudyKind::Frequency;
    assert!(
        !validation_texts(&b.p).iter().any(|m| m.contains("without a harmonic load")),
        "{:?}",
        validation_texts(&b.p)
    );
}
