//! A kind wired to a BC-import interface of an analysis component that the component cannot import
//! (e.g. a heat capacity `th_mass` wired to `echem_fuel_cell.thermal` or `th_point_kinetics.thermal`)
//! must be reported as a warning by the model check so the map wire is never silently dropped.

use omp::demos::{B, n};
use omp::electrochem::comps::FUEL_CELL;
use omp::mhd::comps::{MHD_BLANKET_DUCT, TH_POINT_KINETICS};
use omp::validate::validate;

#[test]
fn unaccepted_thermal_kind_is_reported_on_the_stack() {
    let mut b = B::new("fuel cell with a heat capacity", "");
    let s = b.add(FUEL_CELL, "Stack", 0.0, 0.0, &[("temp", n(353.15))]);
    let m = b.add("th_mass", "Node", 200.0, 0.0, &[("T0", n(300.0))]);
    b.con(s, "thermal", m, "node");
    let issues = validate(&b.p);
    assert!(
        issues.iter().any(|i| !i.error && i.comp == Some(s) && i.msg.contains("th_mass")),
        "expected a warning on the stack that names th_mass, got {:#?}",
        issues
            .iter()
            .map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg))
            .collect::<Vec<_>>()
    );
}

#[test]
fn unaccepted_thermal_kind_is_reported_on_mhd_and_point_kinetics() {
    for (kind, name) in [(MHD_BLANKET_DUCT, "BlanketDuct"), (TH_POINT_KINETICS, "PkLoop")] {
        let mut b = B::new("mhd/pk with unaccepted thermal mass", "");
        let comp = b.add(kind, name, 0.0, 0.0, &[]);
        let m = b.add("th_mass", "Node", 200.0, 0.0, &[("T0", n(300.0))]);
        b.con(comp, "thermal", m, "node");
        let issues = validate(&b.p);
        assert!(
            issues.iter().any(|i| !i.error && i.comp == Some(comp) && i.msg.contains("th_mass")),
            "{kind}: expected a warning naming th_mass, got {:#?}",
            issues
                .iter()
                .map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg))
                .collect::<Vec<_>>()
        );
    }
}
