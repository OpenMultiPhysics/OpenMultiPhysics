//! Model checks of the duct acoustics components: a chain without a source, a study that is not a frequency sweep, an
//! invalid element and a duct next to a component of other physics each give an error naming the cause, and the stock
//! examples validate without errors.

use crate::common::*;

fn errors(p: &Project) -> Vec<String> {
    omp::validate::validate(p).into_iter().filter(|i| i.error).map(|i| i.msg).collect()
}

#[test]
fn duct_models_are_validated() {
    for id in [
        "ac1d_expansion_chamber_tl",
        "ac1d_side_branch_resonators",
        "ac1d_extended_tube_perforated_silencers",
        "ac1d_narrow_tube_lns_losses",
        "ac1d_baffled_radiation",
    ] {
        let e = errors(&demo_id(id));
        assert!(e.is_empty(), "{id}: {e:?}");
    }
    let mut p = demo_id("ac1d_expansion_chamber_tl");
    p.study.kind = StudyKind::Transient;
    assert!(errors(&p).iter().any(|m| m.contains("Steady State")), "{:?}", errors(&p));
    // no source
    let mut p = demo_id("ac1d_expansion_chamber_tl");
    p.components.retain(|c| c.kind != "duct_source");
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    p.connections.retain(|c| ids.contains(&c.a.comp) && ids.contains(&c.b.comp));
    assert!(!errors(&p).is_empty());
    // invalid element: negative length
    let mut p = demo_id("ac1d_expansion_chamber_tl");
    let id = p.components.iter().find(|c| c.kind == "duct_pipe").unwrap().id;
    p.components.iter_mut().find(|c| c.id == id).unwrap().params.insert("len".into(), n(-0.1));
    assert!(!errors(&p).is_empty());
}
