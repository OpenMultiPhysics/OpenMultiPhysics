//! Nested subassemblies with different parameters per instance. Two of the RC branches of the example are grouped
//! into a 'Pair' whose parameters R2 and R3 are passed through to the resistors of the inner instances; two
//! instances of the pair get different values. Each capacitor follows v_C = 5·(1 − exp(−t/RC)) with its own RC, and
//! the results are found under the full path ('Pair B/Branch 2/C').

use crate::common::*;
use omp::subassembly as sub;

fn id_of(p: &Project, name: &str) -> u32 {
    p.components.iter().find(|c| c.name == name).map(|c| c.id).unwrap_or_else(|| panic!("no component {name}"))
}

#[test]
fn subassembly_nested_instances() {
    let mut p = demo_id("subassembly_rc_bank");
    // group branches 2 (2 kΩ, 1 µF) and 3 (2 kΩ, 2 µF) into a pair
    let (b2, b3) = (id_of(&p, "Branch 2"), id_of(&p, "Branch 3"));
    let g = sub::group(&mut p, &[b2, b3], Some("Pair")).expect("group");
    assert_eq!(g.def, "Pair");
    assert_eq!(g.ports.len(), 4, "the pins of both branches leave the group: {:?}", g.ports);
    let pair_a = g.instance;
    // inside the pair: pass the resistances of the two inner instances through as parameters
    sub::enter(&mut p, pair_a).expect("enter");
    let (i2, i3) = (id_of(&p, "Branch 2"), id_of(&p, "Branch 3"));
    sub::expose_param(&mut p, i2, "R", Some("R2"), None).expect("expose R2");
    sub::expose_param(&mut p, i3, "R", Some("R3"), None).expect("expose R3");
    assert!(sub::exit(&mut p));
    p.rename(pair_a, "Pair A");

    // a second pair with other resistances: 4 kΩ (tau = 4 ms with 1 µF) and 0.5 kΩ (tau = 1 ms with 2 µF)
    let pair_b = sub::add_instance(&mut p, "Pair", [320.0, 460.0], Some("Pair B")).expect("instance");
    p.set(pair_b, "R2", n(4e3));
    p.set(pair_b, "R3", n(0.5e3));
    let (v, gnd) = (id_of(&p, "V1"), id_of(&p, "GND"));
    for port in sub::comp_interfaces(&p, pair_b).iter().map(|x| x.name.clone()) {
        if port.ends_with(".in") {
            p.connect((v, "p"), (pair_b, port.as_str()));
        } else {
            p.connect((pair_b, port.as_str()), (gnd, "p"));
        }
    }

    let flat = sub::flatten(&p).expect("flatten");
    assert!(flat.project.components.iter().all(|c| c.sub.is_none()), "no instance is left after flattening");
    let names: Vec<&str> = flat.project.components.iter().map(|c| c.name.as_str()).collect();
    for want in ["Pair A/Branch 2/R", "Pair A/Branch 3/C", "Pair B/Branch 2/R", "Pair B/Branch 3/C", "Branch 1/C"] {
        assert!(names.contains(&want), "{want} in {names:?}");
    }

    let r = run(&p, 0);
    // (path, R [ohm], C [F])
    let caps = [
        ("Branch 1/C", 1e3, 1e-6),
        ("Pair A/Branch 2/C", 2e3, 1e-6),
        ("Pair A/Branch 3/C", 2e3, 2e-6),
        ("Pair B/Branch 2/C", 4e3, 1e-6),
        ("Pair B/Branch 3/C", 0.5e3, 2e-6),
    ];
    for (path, res, cap) in caps {
        let tau = res * cap;
        let vc = channel(&r, path, "voltage");
        for (t, y) in r.time.iter().zip(&vc) {
            let exact = 5.0 * (1.0 - (-t / tau).exp());
            assert!((y - exact).abs() < 0.01, "{path} t = {t}: {y} vs {exact}");
        }
    }
    // the exposed values really differ between the instances
    let a = last(&r, "Pair A/Branch 2/C", "voltage");
    let b = last(&r, "Pair B/Branch 2/C", "voltage");
    assert!(a > b + 0.35, "tau 2 ms charges further than tau 4 ms: {a} vs {b}");
}
