//! `connect` guidance for every pair of interface domains.
//!
//! Only interfaces of the same domain connect. When an agent wires two components of different domains, the error has to
//! name the way out: the library kinds that have an interface in both domains (the bridging components), or, when no
//! kind has both, say so and suggest a chain through a middle domain. For every unordered pair of the 14 domains the
//! test takes one library kind whose interfaces are all in the first domain and one for the second (a "pure" kind, so
//! the domains named in the message are exactly the two), tries `connect` without interface names and checks:
//! - the message says "different domains" and names the domain of each component,
//! - the bridging kinds listed are all library kinds that have an interface in each of the two domains, in library
//!   order without truncation, and each of them is described by `describe_component` with a "couples:" line that names
//!   both domains,
//! - a pair without a bridging kind says that no single component bridges it.
//!
//! A second test covers the other texts of `connect`: several valid interface pairs (the list of pairs), an interface
//! pair that is connected already, and a component connected to itself.

use omp::library::{Domain, library};
use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

const DOMAINS: [Domain; 14] = [
    Domain::Mech,
    Domain::Shaft,
    Domain::Vehicle,
    Domain::Acoustic,
    Domain::Electric,
    Domain::Magnetic,
    Domain::Signal,
    Domain::Heat,
    Domain::Gas,
    Domain::Fluid,
    Domain::Refrigerant,
    Domain::Valvetrain,
    Domain::Liquid,
    Domain::Duct,
];

/// Fails to compile when a domain is added, so that this test is extended with it.
#[allow(dead_code)]
fn every_domain_is_listed(d: Domain) {
    match d {
        Domain::Mech
        | Domain::Shaft
        | Domain::Vehicle
        | Domain::Acoustic
        | Domain::Electric
        | Domain::Magnetic
        | Domain::Signal
        | Domain::Heat
        | Domain::Gas
        | Domain::Fluid
        | Domain::Refrigerant
        | Domain::Valvetrain
        | Domain::Liquid
        | Domain::Duct => {}
    }
}

/// First library kind whose interfaces are all in `d` (the thermal FE part is the one kind that wires across the heat
/// and 3D domains, so it is not used as the representative of either).
fn pure_kind(d: Domain) -> Option<&'static str> {
    library()
        .iter()
        .find(|k| k.kind != "fe_solid" && !k.interfaces.is_empty() && k.interfaces.iter().all(|i| i.domain == d))
        .map(|k| k.kind)
}

/// Library kinds with an interface in both domains, in library order.
fn bridging(a: Domain, b: Domain) -> Vec<&'static str> {
    library()
        .iter()
        .filter(|k| k.interfaces.iter().any(|i| i.domain == a) && k.interfaces.iter().any(|i| i.domain == b))
        .map(|k| k.kind)
        .collect()
}

#[test]
fn every_pair_of_domains_names_the_bridging_kinds_or_says_none_exists() {
    let reps: Vec<(Domain, &'static str)> = DOMAINS.iter().filter_map(|d| pure_kind(*d).map(|k| (*d, k))).collect();
    let missing: Vec<&str> = DOMAINS.iter().filter(|d| pure_kind(**d).is_none()).map(|d| d.name()).collect();
    eprintln!("domains without a pure kind (not covered): {missing:?}");
    assert!(reps.len() >= 10, "only {} of 14 domains have a single-domain kind; missing {missing:?}", reps.len());

    let mut described: HashMap<String, String> = HashMap::new();
    let (mut pairs, mut with_bridge, mut without_bridge, mut max_bridges) = (0, 0, 0, 0usize);
    for (i, (da, ka)) in reps.iter().enumerate() {
        for (db, kb) in reps.iter().skip(i + 1) {
            let l = Local::new();
            ok(&l, "add_component", json!({"kind": ka, "name": "A"}));
            ok(&l, "add_component", json!({"kind": kb, "name": "B"}));
            let e = call(&l, "connect", json!({"a": "A", "b": "B"})).expect_err(&format!(
                "{ka} ({}) and {kb} ({}) must not connect",
                da.name(),
                db.name()
            ));
            let ctx = format!("{ka} ({}) - {kb} ({}):\n{e}", da.name(), db.name());
            pairs += 1;

            assert!(e.contains("cannot connect A and B"), "{ctx}");
            assert!(e.contains("different domains"), "{ctx}");
            assert!(
                e.contains(&format!("(A: {}; B: {})", da.name(), db.name())),
                "the message names the domain of each component\n{ctx}"
            );
            assert!(e.contains("only interfaces of the same domain connect"), "{ctx}");
            assert!(e.contains("Interfaces of A: ") && e.contains("interfaces of B: "), "{ctx}");

            let expected = bridging(*da, *db);
            if expected.is_empty() {
                without_bridge += 1;
                assert!(e.contains("No single component bridges them"), "{ctx}");
                assert!(e.contains("chain through a middle domain"), "{ctx}");
                assert!(!e.contains("Components that bridge them"), "{ctx}");
                continue;
            }
            with_bridge += 1;
            let tail =
                e.split("Components that bridge them: ").nth(1).unwrap_or_else(|| panic!("no bridge list\n{ctx}"));
            let listed: Vec<&str> = tail.split(" (describe_component shows how)").next().unwrap().split(", ").collect();
            assert_eq!(listed, expected, "every bridging library kind must be listed without truncation\n{ctx}");
            max_bridges = max_bridges.max(listed.len());
            assert!(!e.contains("No single component bridges them"), "{ctx}");

            // every named kind couples the two domains, as the description says
            for k in listed.iter().copied() {
                let d = described
                    .entry(k.to_string())
                    .or_insert_with(|| ok(&Local::new(), "describe_component", json!({"kind": k})));
                assert!(
                    d.contains("couples:") && d.contains(da.name()) && d.contains(db.name()),
                    "{k} is named as a bridge of {} / {} but its description does not say so:\n{d}",
                    da.name(),
                    db.name()
                );
            }
        }
    }
    eprintln!(
        "{pairs} domain pairs: {with_bridge} with bridging kinds (max {max_bridges} bridges), {without_bridge} without"
    );
    assert_eq!(pairs, reps.len() * (reps.len() - 1) / 2);
    assert!(
        max_bridges > 8,
        "expected at least one domain pair with more than 8 bridging kinds to exercise non-truncation (max {max_bridges})"
    );
    // the shaft to 3D bridge is the documented one
    assert!(with_bridge > 0 && without_bridge > 0, "both outcomes expected");
}

#[test]
fn ambiguous_connected_already_and_self_connections_say_what_to_do() {
    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R1"}));
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R2"}));

    // two resistors: four electrical pin pairs fit, the message lists them with the argument names to use
    let e = call(&l, "connect", json!({"a": "R1", "b": "R2"})).unwrap_err();
    assert!(e.contains("ambiguous: give interface_a / interface_b"), "{e}");
    assert!(e.contains("Valid pairs (a.interface — b.interface)"), "{e}");
    for pair in ["p — p", "p — n", "n — p", "n — n"] {
        assert!(e.contains(pair), "{pair} missing in: {e}");
    }

    // an unknown interface lists the interfaces of the component
    let e = call(&l, "connect", json!({"a": "R1", "b": "R2", "interface_a": "plus", "interface_b": "p"})).unwrap_err();
    assert!(e.contains("R1 has no interface 'plus'") && e.contains("interfaces: p (electrical pin"), "{e}");

    // a pair given explicitly connects; the same pair again, in either order, is refused as connected already
    assert_eq!(
        ok(&l, "connect", json!({"a": "R1", "b": "R2", "interface_a": "p", "interface_b": "p"})),
        "connected R1.p — R2.p"
    );
    let e = call(&l, "connect", json!({"a": "R1", "b": "R2", "interface_a": "p", "interface_b": "p"})).unwrap_err();
    assert!(e.contains("these interfaces are already connected"), "{e}");
    let e = call(&l, "connect", json!({"a": "R2", "b": "R1", "interface_a": "p", "interface_b": "p"})).unwrap_err();
    assert!(e.contains("these interfaces are already connected"), "{e}");
    // with the other interface left out, the pair that is taken is not chosen again: the one that is left is
    let r = ok(&l, "connect", json!({"a": "R1", "b": "R2", "interface_a": "p"}));
    assert_eq!(r, "connected R1.p — R2.n");

    // a component with itself
    let e = call(&l, "connect", json!({"a": "R1", "b": "R1"})).unwrap_err();
    assert!(e.contains("cannot be connected to itself"), "{e}");
}
