//! Models saved before subassemblies existed (format 1, no 'subs' key) still load and run unchanged: migrating sets
//! the current format, adds no definitions, keeps every component, and a second migration changes nothing.

use crate::common::*;

#[test]
fn subassembly_migrate_old_file() {
    let current = demo_id("el_rc_step");
    // what an older version wrote: format 1, no definitions
    let mut v = serde_json::to_value(&current).unwrap();
    let o = v.as_object_mut().unwrap();
    o.insert("format".into(), serde_json::json!(1));
    assert!(o.remove("subs").is_none(), "a model without subassemblies stores no 'subs'");
    let text = v.to_string();
    assert!(!text.contains("subassembly"));

    let mut old: Project = serde_json::from_str(&text).unwrap();
    assert_eq!(old.format, 1);
    assert!(old.subs.is_empty());
    omp::migrate::migrate(&mut old);
    assert_eq!(old.format, omp::model::FORMAT);
    assert!(old.subs.is_empty() && old.nav.is_empty());
    assert_eq!(old, current, "migrating an old model changes nothing but the format number");
    let before = old.clone();
    omp::migrate::migrate(&mut old);
    assert_eq!(old, before, "migrating twice changes nothing");

    // a file from before versions were stored (no 'format' key) loads and migrates as well
    let mut v0 = serde_json::to_value(&current).unwrap();
    v0.as_object_mut().unwrap().remove("format");
    let mut zero: Project = serde_json::from_value(v0).unwrap();
    assert_eq!(zero.format, 0);
    omp::migrate::migrate(&mut zero);
    assert_eq!(zero.format, omp::model::FORMAT);
    assert!(zero.subs.is_empty());
    assert!(zero.components.iter().all(|c| c.sub.is_none()));

    // the old model runs like the current one
    let (a, b) = (run(&old, 0), run(&current, 0));
    assert_eq!(channel(&a, "C1", "voltage"), channel(&b, "C1", "voltage"));
}
