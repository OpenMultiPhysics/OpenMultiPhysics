//! General model-check rule: Unknown attribute keys are reported by the model check as a warning that names the component and suggests the nearest
//! library key (`masss` -> `mass`), or says the key is ignored; a model with library attributes only has none.

use crate::common::*;

#[test]
fn model_check_unknown_attribute_suggestion() {
    let mut b = B::new("x", "");
    let body = b.add("body", "Mass1", 0.0, 0.0, &[]);
    b.p.comp_mut(body).unwrap().params.insert("masss".into(), Value::Num(3.0));
    b.p.comp_mut(body).unwrap().params.insert("bogus_key".into(), Value::Num(1.0));
    let t = validation_texts(&b.p);
    assert!(
        t.iter()
            .any(|m| m.starts_with("warning Mass1: unknown attribute 'masss'") && m.contains("did you mean 'mass'")),
        "{t:?}"
    );
    assert!(t.iter().any(|m| m.contains("unknown attribute 'bogus_key'") && m.contains("ignored")), "{t:?}");
    // a model with only library attributes has none
    let ok = demo_id("pendulum");
    assert!(!validation_texts(&ok).iter().any(|m| m.contains("unknown attribute")), "{:?}", validation_texts(&ok));
}
