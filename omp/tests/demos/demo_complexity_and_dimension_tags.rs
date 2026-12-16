//! Example registry tags: `Complexity` (ordering, names, every level used) and `Demo::has_dim` (a dimension list like
//! "0D+3D" matches each of its parts, nothing else), plus uniqueness of example ids. Structural check of the registry, no
//! numerical reference.

use crate::common::*;
use omp::demos::{Complexity, Demo};
use std::collections::HashSet;

fn tagged(dim: &'static str) -> Demo {
    Demo {
        id: "x",
        dim,
        topic: "Applications",
        name: "X",
        chrono: "",
        complexity: Complexity::Intermediate,
        build: || Project::default(),
    }
}

#[test]
fn has_dim_matches_each_part_of_a_combined_dimension() {
    let d = tagged("0D+3D");
    assert!(d.has_dim("0D") && d.has_dim("3D"), "'0D+3D' matches both parts");
    assert!(!d.has_dim("1D") && !d.has_dim("2D"));
    assert!(!d.has_dim("0D+3D"), "the combined text is not a dimension");
    assert!(!d.has_dim("0") && !d.has_dim("D") && !d.has_dim(""), "partial text does not match");

    let d = tagged("0D");
    assert!(d.has_dim("0D") && !d.has_dim("3D"));
    let d = tagged("1D+2D+3D");
    assert!(d.has_dim("1D") && d.has_dim("2D") && d.has_dim("3D") && !d.has_dim("0D"));
    let d = tagged("0D + 3D");
    assert!(d.has_dim("0D") && d.has_dim("3D"), "blanks around the '+' are ignored");
}

#[test]
fn has_dim_agrees_with_every_registered_dim_string() {
    for d in demos() {
        let parts: Vec<&str> = d.dim.split('+').collect();
        for p in &parts {
            assert!(d.has_dim(p), "{}: dim '{}' must match its part '{p}'", d.id, d.dim);
        }
        let matched = ["0D", "1D", "2D", "3D"].into_iter().filter(|x| d.has_dim(x)).count();
        assert_eq!(matched, parts.len(), "{}: dim '{}'", d.id, d.dim);
    }
}

#[test]
fn complexity_levels_are_ordered_named_and_all_used() {
    assert!(
        Complexity::Simple < Complexity::Intermediate
            && Complexity::Intermediate < Complexity::Advanced
            && Complexity::Advanced < Complexity::Flagship
    );
    assert_eq!(
        Complexity::ALL,
        [Complexity::Simple, Complexity::Intermediate, Complexity::Advanced, Complexity::Flagship]
    );
    assert_eq!(Complexity::ALL.map(|c| c.name()), ["Simple", "Intermediate", "Advanced", "Flagship"]);
    let all = demos();
    for c in Complexity::ALL {
        assert!(all.iter().any(|d| d.complexity == c), "no example is tagged {}", c.name());
    }
}

#[test]
fn example_ids_are_unique() {
    let mut ids = HashSet::new();
    for d in demos() {
        assert!(ids.insert(d.id), "duplicate example id {}", d.id);
    }
}
