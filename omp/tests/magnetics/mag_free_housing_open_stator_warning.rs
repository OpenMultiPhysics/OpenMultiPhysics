//! Model check of a rotation motion link whose stator is left open. The field torque acts on the rotor, and an
//! unwired stator is ground, so a housing that is free in the model would receive no opposite torque. The check
//! warns about a lone rotation link with a wired rotor body and no `stator_body` / `stator_shaft`, and stays
//! silent when the housing is wired to `stator_body` or when `stator_body` is wired to a ground (a fixed stator,
//! stated on purpose). Structural check of `omp::validate::validate`; no numerical reference.

use crate::common::*;
use omp::validate::validate;

const WARNING: &str = "a free housing receives no opposite torque";

fn has_warning(p: &Project) -> bool {
    validate(p).iter().any(|i| !i.error && i.msg.contains(WARNING))
}

fn id_of(p: &Project, name: &str) -> u32 {
    p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("component {name}")).id
}

#[test]
fn rotation_link_without_stator_warns_about_free_housing() {
    // Housing wired to 'stator_body': no warning.
    let p = demo_id("mag_free_housing_reaction");
    assert!(
        !has_warning(&p),
        "a wired stator must not warn: {:#?}",
        validate(&p).iter().map(|i| &i.msg).collect::<Vec<_>>()
    );
    assert!(validate(&p).iter().all(|i| !i.error), "the example must have no model-check error");

    // Stator interface open: warning (not an error).
    let mut open = p.clone();
    let link = id_of(&open, "TorqueLink");
    open.connections.retain(|c| {
        !(c.a.comp == link && c.a.interface == "stator_body") && !(c.b.comp == link && c.b.interface == "stator_body")
    });
    assert!(
        has_warning(&open),
        "an open 'stator_body' must warn: {:#?}",
        validate(&open).iter().map(|i| &i.msg).collect::<Vec<_>>()
    );
    assert!(validate(&open).iter().all(|i| !i.error), "the open stator is a warning, not an error");

    // 'stator_body' wired to a ground confirms a fixed stator: no warning.
    let mut fixed = open.clone();
    let gnd = fixed.add("ground", [900.0, 400.0]);
    fixed.connect((link, "stator_body"), (gnd, "frame"));
    assert!(!has_warning(&fixed), "a stator wired to ground must not warn");

    // Fixed housing (ordinary grounded-stator rotor) with open 'stator_body': no spurious warning.
    let mut grounded_housing = open.clone();
    let housing = id_of(&grounded_housing, "Housing");
    grounded_housing.set(housing, "fixed", b(true));
    assert!(!has_warning(&grounded_housing), "a rotor whose housing is fixed must not emit a free-housing warning");

    // The shaft variant (rotor shaft and stator shaft) has no body wired: no warning either.
    let q = demo_id("mag_free_stator_shaft_reaction");
    assert!(!has_warning(&q), "shaft link with a stator shaft must not warn");
}
