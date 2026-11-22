//! all demos are valid.

mod common;
use common::*;

#[test]
fn all_demos_are_valid() {
    for d in demos() {
        let p = (d.build)();
        let errs: Vec<String> = omp::validate::validate(&p).into_iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
        assert!(errs.is_empty(), "{}: {:?}", d.name, errs);
    }
}
