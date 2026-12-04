//! Every example has a model description of at least 30 characters (what it shows), a physics group and components.
//! Structural check of the registry, no numerical reference.

use crate::common::*;

#[test]
fn every_example_has_a_description_and_belongs_to_a_physics_group() {
    let phys = omp::demos::demo_physics();
    for (i, d) in demos().iter().enumerate() {
        let p = (d.build)();
        assert!(p.description.trim().len() >= 30, "{}: the model description is empty or too short", d.id);
        assert!(!phys[i].is_empty(), "{}: no physics group", d.id);
        assert!(!p.components.is_empty(), "{}: no components", d.id);
    }
}
