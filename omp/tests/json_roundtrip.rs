//! json roundtrip.

mod common;
use common::*;

#[test]
fn json_roundtrip() {
    for d in demos() {
        let p = (d.build)();
        let s = serde_json::to_string(&p).unwrap();
        let mut q: Project = serde_json::from_str(&s).unwrap();
        assert_eq!(p, q);
        // current models need no migration
        omp::migrate::migrate(&mut q);
        assert_eq!(p, q, "{}", d.name);
    }
}
