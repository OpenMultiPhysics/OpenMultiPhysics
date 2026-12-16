//! `Physics::short` labels of the library filter buttons and `Physics::parse` (full names, name prefixes, short labels).
//! Specification, no numerical reference: a short label has at most four characters (it must fit a filter button), differs
//! for every physics type, and is accepted by `parse` as a synonym of the full name; the earlier behavior of `parse`
//! (case-insensitive prefix of the full name, trimmed, empty is `None`) is unchanged.

use omp::library::Physics;
use std::collections::HashSet;

/// Exhaustive on purpose: a new variant must be added here and to `Physics::ALL`.
fn listed(p: Physics) -> bool {
    match p {
        Physics::Acoustics
        | Physics::Cfd
        | Physics::Chemistry
        | Physics::Electric
        | Physics::Fluids
        | Physics::Magnetic
        | Physics::Mechanics
        | Physics::Thermal => true,
    }
}

#[test]
fn short_labels_have_at_most_four_characters_and_are_unique() {
    assert_eq!(Physics::ALL.len(), 8);
    let mut seen = HashSet::new();
    for p in Physics::ALL {
        assert!(listed(p));
        let s = p.short();
        assert!(!s.is_empty() && s.chars().count() <= 4, "{p:?}: short label '{s}' is longer than four characters");
        assert!(seen.insert(s.to_lowercase()), "{p:?}: short label '{s}' is used twice (case-insensitively)");
    }
}

#[test]
fn parse_accepts_full_names_and_their_prefixes() {
    for p in Physics::ALL {
        assert_eq!(Physics::parse(p.name()), Some(p), "full name '{}'", p.name());
        assert_eq!(Physics::parse(&p.name().to_uppercase()), Some(p), "upper case '{}'", p.name());
        assert_eq!(
            Physics::parse(&format!("  {}  ", p.name().to_lowercase())),
            Some(p),
            "blanks around '{}'",
            p.name()
        );
    }
    for (text, want) in [
        ("acoustic", Physics::Acoustics),
        ("chem", Physics::Chemistry),
        ("electric", Physics::Electric),
        ("fluid", Physics::Fluids),
        ("magnet", Physics::Magnetic),
        ("mechanic", Physics::Mechanics),
        ("therm", Physics::Thermal),
        ("cfd", Physics::Cfd),
    ] {
        assert_eq!(Physics::parse(text), Some(want), "prefix '{text}'");
    }
}

#[test]
fn parse_accepts_short_labels_in_any_case() {
    for p in Physics::ALL {
        let s = p.short();
        assert_eq!(Physics::parse(s), Some(p), "short label '{s}'");
        assert_eq!(Physics::parse(&s.to_lowercase()), Some(p), "short label '{}'", s.to_lowercase());
        assert_eq!(Physics::parse(&s.to_uppercase()), Some(p), "short label '{}'", s.to_uppercase());
    }
    assert_eq!(Physics::parse("lbm"), Some(Physics::Cfd));
    assert_eq!(Physics::parse("mech"), Some(Physics::Mechanics));
}

#[test]
fn parse_rejects_empty_and_unknown_text() {
    assert_eq!(Physics::parse(""), None);
    assert_eq!(Physics::parse("   "), None);
    assert_eq!(Physics::parse("plasma"), None);
    assert_eq!(Physics::parse("lbmx"), None, "a short label is matched whole, not as a prefix");
}
